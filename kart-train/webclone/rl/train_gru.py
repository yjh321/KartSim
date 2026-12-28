"""PPO trainer with a recurrent (GRU) policy: the same race environment, rewards and options as train.py.

The kart's state at one decision does not show everything that matters: how a drift has been building up,
what the last few decisions did, how the kart has been sliding. train.py's MLP sees one observation at a time;
here the actor and the critic each carry a GRU memory from decision to decision.

  network   observation -> Linear + Tanh -> GRUCell -> head, separately for the actor and the critic
  memory    reset to zero whenever a race ends (finished, fell, stuck, time limit) and a new one begins
  update    the round is cut into sequences of --seq-len decisions per race; each sequence is replayed from the
            memory the acting policy had at its first decision. --minibatch still counts decisions

Train:   python -u train_gru.py --map village_R01 --name r01-gru --hours 2
Resume:  python -u train_gru.py --map village_R01 --name r01-gru --hours 2 --resume
Race:    python -u train_gru.py --map village_R01 --name r01-gru --race
Stop:    create an empty file runs/<name>/STOP; the trainer saves and exits after the current round.

Checkpoints are marked arch=gru. train.py, the panel, export and live driving only know the MLP policy and cannot
load them; this trainer refuses MLP checkpoints in turn (no --init from a train.py run).
"""
import argparse
import copy
import csv
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import kart_build
import race_options
import native_engine
import virtual_walls
from action_space import HEADS, observation_weights
from train import (BASE_REPEAT, CLIENT, HERE, OBS_BOOSTER, OBS_DRIFTING, OBS_EXCEEDING, OBS_MINI_BOOST, OBS_WALL,
                   OUTCOMES, PACKED, RULES, TICK_S, Background, VecEnv, Worker, accept_remote, apply_repeat_defaults,
                   average, choose_device, encode, eval_wall_seconds, kart_profile_digest, materially_regressed,
                   pipeline_groups, prepare, record_farthest, resume_configuration_error, serve_sims,
                   system_cpu_times, telemetry_text, to_cpu, write_json_best_effort)


def init_linear(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Recurrent(nn.Module):
    """observation -> Linear + Tanh -> GRUCell -> head. One step at a time, so a memory can be reset mid-sequence."""

    def __init__(self, inp, hidden, out, out_gain):
        super().__init__()
        self.encoder = init_linear(nn.Linear(inp, hidden), 2 ** 0.5)
        self.gru = nn.GRUCell(hidden, hidden)
        for name, parameter in self.gru.named_parameters():
            if name.startswith("weight"):
                nn.init.orthogonal_(parameter)
            else:
                nn.init.zeros_(parameter)
        self.head = init_linear(nn.Linear(hidden, out), out_gain)

    def forward(self, x, h):
        h = self.gru(torch.tanh(self.encoder(x)), h)
        return self.head(h), h


class GRUPolicy(nn.Module):
    """Actor and critic with a memory each. The memory is one tensor [2, batch, hidden]: 0 actor, 1 critic."""

    def __init__(self, obs_dim, hidden=256, heads=None, reverse_start=False):
        super().__init__()
        self.heads = list(HEADS if heads is None else heads)
        self.hidden = hidden
        self.actor = Recurrent(obs_dim, hidden, sum(self.heads), 0.01)
        self.critic = Recurrent(obs_dim, hidden, 1, 1.0)
        # The same starting habits as train.py: mostly holding forward, rarely drifting or boosting.
        with torch.no_grad():
            steer_bias = [0, 0, 0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0, 1.5, -0.5]
            self.actor.head.bias.copy_(torch.tensor(steer_bias + accel_bias + [0.75, -0.75, 0.5, -0.5, 0.75, -0.75]))
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

    def initial_state(self, batch, device=None):
        return torch.zeros(2, batch, self.hidden, device=self.obs_mean.device if device is None else device)

    def update_norm(self, obs):
        mean, var, count = obs.mean(0), obs.var(0), obs.shape[0]
        delta, total = mean - self.obs_mean, self.obs_count + count
        self.obs_var.copy_((self.obs_var * self.obs_count + var * count + delta ** 2 * self.obs_count * count / total) / total)
        self.obs_mean.add_(delta * count / total)
        self.obs_count.copy_(total)

    def norm(self, obs):
        return ((obs - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8, 8)

    def step(self, x, h):
        """One decision from a normalised observation: (logits, value, memory after it)."""
        logits, actor_h = self.actor(x, h[0])
        value, critic_h = self.critic(x, h[1])
        return logits, value.squeeze(-1), torch.stack((actor_h, critic_h))

    @torch.no_grad()
    def act(self, obs, h, deterministic=False):
        """(actions, log-probability, value, memory after this decision) for a batch of races."""
        logits, value, h = self.step(self.norm(obs), h)
        # Gumbel-max sampling over log-softmax logits, as in train.py.
        actions, logp = [], 0
        for part in logits.split(self.heads, dim=-1):
            log_probs = part.log_softmax(-1)
            if deterministic:
                choice = part.argmax(-1)
            else:
                choice = (log_probs - torch.empty_like(log_probs).exponential_().log()).argmax(-1)
            actions.append(choice)
            logp = logp + log_probs.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        return torch.stack(actions, -1), logp, value, h

    @torch.no_grad()
    def value(self, obs, h):
        return self.critic(self.norm(obs), h[1])[0].squeeze(-1)

    def evaluate(self, obs, action, h0, first):
        """Replay sequences. obs [L, N, D], action [L, N, heads], h0 [2, N, hidden], first [L, N] is 1 where a
        new race begins at that decision (its memory starts from zero). Returns logp, entropy, value, each [L, N]."""
        x = self.norm(obs)
        h, logits, values = h0, [], []
        for k in range(obs.shape[0]):
            h = h * (1 - first[k]).view(1, -1, 1)
            step_logits, value, h = self.step(x[k], h)
            logits.append(step_logits)
            values.append(value)
        dists = [torch.distributions.Categorical(logits=part, validate_args=False)
                 for part in torch.stack(logits).split(self.heads, dim=-1)]
        logp = sum(d.log_prob(action[..., i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        return logp, entropy, torch.stack(values)


def to_sequences(x, length):
    """[T, B, ...] -> [length, chunks * B, ...]: column n * B + b holds race b's decisions n * length … n * length +
    length - 1. The last chunk is padded with zeros when T is not a multiple of length."""
    chunks = -(-x.shape[0] // length)
    pad = chunks * length - x.shape[0]
    if pad:
        x = torch.cat([x, x.new_zeros((pad, *x.shape[1:]))])
    x = x.reshape(chunks, length, *x.shape[1:]).transpose(0, 1)
    return x.reshape(length, chunks * x.shape[2], *x.shape[3:])


def race(policy, env, device, deterministic, repeat, stop_file=None):
    """Interrupt the eval subprocess even if Python is blocked reading its pipe."""
    done = threading.Event()
    interrupted = []

    def watch():
        eval_seconds = eval_wall_seconds(repeat)
        deadline = time.monotonic() + eval_seconds
        while not done.wait(0.25):
            reason = ("stop requested" if stop_file is not None and stop_file.exists()
                      else f"evaluation wall-clock timeout (limit={eval_seconds:g} s)" if time.monotonic() >= deadline else None)
            if reason is None:
                continue
            interrupted.append(reason)
            for worker in env.workers:
                try:
                    worker.proc.kill()
                except ProcessLookupError:
                    pass
            return

    watchdog = threading.Thread(target=watch, daemon=True)
    watchdog.start()
    try:
        result = drive_race(policy, env, device, deterministic, repeat)
    except (SystemExit, OSError):
        if not interrupted:
            raise
        result = None
    finally:
        done.set()
        watchdog.join()
    if interrupted:
        raise InterruptedError(interrupted[0])
    return result


def drive_race(policy, env, device, deterministic, repeat):
    """One full race from the official start, the memory starting empty. Returns (outcome, seconds, progress m, what the driver did)."""
    obs = env.reset()
    hidden = policy.initial_state(1, device)
    counts = {"boosters": 0, "mini_boosts": 0, "exceeds": 0}
    was = {"boosters": 0.0, "mini_boosts": 0.0, "exceeds": 0.0}
    collisions, touching = 0, False
    drifting = steps = 0
    previous = obs[0].copy()
    last_charge = last_use = final_500_at = None
    while True:
        action, _, _, hidden = policy.act(torch.from_numpy(obs).to(device), hidden, deterministic)
        obs, final, tail = env.step(encode(action))
        result_obs = final if tail[0, 1] != 0 else obs
        contact = bool(result_obs[0, OBS_WALL] > 0.5)
        collisions += contact and not touching
        touching = contact
        current = result_obs[0]
        steps += 1
        drifting += current[OBS_DRIFTING] > 0.5
        for key, index in (("boosters", OBS_BOOSTER), ("mini_boosts", OBS_MINI_BOOST), ("exceeds", OBS_EXCEEDING)):
            counts[key] += current[index] > 0.5 and was[key] <= 0.5
            was[key] = current[index]
        elapsed = float(tail[0, 4]) * repeat * TICK_S
        if tail[0, 2] == 1:
            elapsed = float(tail[0, 5]) / 1000
        remaining = float(previous[81]) * 1000 if len(previous) == 82 else None
        if remaining is not None and remaining <= 500 and final_500_at is None:
            final_500_at = (steps - 1) * repeat * TICK_S
        if current[11] > previous[11] + 1e-5 or current[12] > previous[12] + 0.25:
            last_charge = remaining
        if current[12] < previous[12] - 0.25 or (current[OBS_BOOSTER] > 0.5 and previous[OBS_BOOSTER] <= 0.5):
            last_use = remaining
        previous = current.copy()
        if tail[0, 1] != 0:
            outcome = OUTCOMES[int(tail[0, 2])]
            seconds = tail[0, 5] / 1000 if outcome == "finished" else tail[0, 4] * repeat * TICK_S
            did = (f"boosters={counts['boosters']} mini_boosts={counts['mini_boosts']} exceeds={counts['exceeds']} "
                   f"drifting={drifting / max(steps, 1):.0%} collisions={collisions} "
                   f"end_nitro={round(float(current[12]) * 2)} end_gauge={float(current[11]):.3f}")
            if len(current) == 82:
                def metric(value):
                    return "na" if value is None else f"{value:.3f}"
                did += (f" last_charge_remaining_m={metric(last_charge)} last_use_remaining_m={metric(last_use)}"
                        f" final_500_s={metric(elapsed - final_500_at if outcome == 'finished' and final_500_at is not None else None)}")
            ask = getattr(env.workers[0], "telemetry", None) if getattr(env, "workers", None) else None
            did += telemetry_text(ask()) if ask else ""
            return outcome, float(seconds), float(tail[0, 3]), did


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="village_R01", help="track id in the resource mirror, e.g. village_R01")
    ap.add_argument("--name", default=None, help="run name (default: the map id)")
    ap.add_argument("--laps", type=int, default=0, help="laps of a race (default: what the game's track table says for the map)")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--rules", type=int, default=RULES,
                    help="environment rules version (must match this training package)")
    ap.add_argument("--workers", type=int, default=6, help="env processes (one CPU core each)")
    ap.add_argument("--auto-load", action="store_true",
                    help="accept worker load profiles between rounds without restarting the learner")
    ap.add_argument("--envs", type=int, default=32, help="races per env process")
    ap.add_argument("--pipeline", type=int, default=2,
                    help="env process groups stepped in turn, so simulation overlaps choosing actions (1 = old lock-step)")
    ap.add_argument("--async-update", action=argparse.BooleanOptionalAction, default=False,
                    help="update the network on a thread while a CPU copy drives the next round (one update of policy lag)")
    ap.add_argument("--remote-workers", type=int, default=0,
                    help="extra env processes run by another computer (`--sim-for` there); each has --envs races")
    ap.add_argument("--remote-port", type=int, default=8793, help="TCP port this learner opens for --remote-workers")
    ap.add_argument("--remote-wait", type=int, default=900, help="seconds to wait for every remote env process to connect")
    ap.add_argument("--sim-for", default="",
                    help="host:port of a learner started with --remote-workers: only run env processes for it, no training")
    ap.add_argument("--sim-workers", type=int, default=0, help="with --sim-for: env processes to open (the learner's --remote-workers)")
    ap.add_argument("--rollout", type=int, default=None,
                    help="decisions per env per round (default 256 at --repeat 2, scaled to the same game time)")
    ap.add_argument("--repeat", type=int, default=2, help="physics ticks (16 ms) per decision")
    ap.add_argument("--episode-steps", type=int, default=None,
                    help="longest practice episode in decisions (default 1000 at --repeat 2, scaled to the same game time)")
    ap.add_argument("--official", type=float, default=0.25, help="share of training episodes from the real start")
    ap.add_argument("--finish-aware", action=argparse.BooleanOptionalAction, default=True,
                    help="observe final lap and distance to finish; new runs default on, resume/race retain checkpoint inputs")
    ap.add_argument("--finish-drift-guard", action=argparse.BooleanOptionalAction, default=False,
                    help="disable drift near the finish on the final lap")
    ap.add_argument("--gauge-reward", type=float, default=0.0,
                    help="metres of progress credited for filling the drift gauge once (0 = off)")
    ap.add_argument("--mini-boost-reward", type=float, default=0.0,
                    help="metres of progress credited when a mini-boost starts (0 = off)")
    ap.add_argument("--low-speed-exceed-reward", type=float, default=0.0,
                    help="metres of progress per km/h gained above 8 km/h in the 0.4 s after a successful exceed start (gain capped at 80 km/h); at most once per second (0 = off)")
    ap.add_argument("--flying-start", action="store_true",
                    help="practice starts begin mid-race: moving, with some gauge and boosters in stock")
    ap.add_argument("--wall-penalty", type=float, default=0.4,
                    help="metres of progress taken off for every decision that touches a wall")
    ap.add_argument("--start-section", type=int, default=-1,
                    help="pin practice starts to this track section (-1 = random, the default). Timed races still use the official start")
    ap.add_argument("--kart", type=int, default=0,
                    help="kart itemId to train with (0 = practice kart V1, the default). Ordinary karts use the bundled CSV physics")
    ap.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE,
                    help="race mode: 个人 (default) or 组队")
    ap.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION,
                    help="speed table version (default: 国服)")
    ap.add_argument("--speed-tier", default=race_options.DEFAULT_TIER,
                    help="speed tier for --speed-version (default: 标准)")
    ap.add_argument("--kart-build", default="",
                    help="the kart's garage build (改装) as a kart_build.py code, e.g. e1080h1080w1080b1080c132393 "
                         "(default: the stock kart). It changes the kart's physics like the game's garage does")
    ap.add_argument("--borrow-kart", type=int,
                    help="RECORD ONLY: itemId of the kart whose network weights this run started from (0 = practice kart). "
                         "Does not affect physics or reward; best time always starts fresh and is earned by this kart")
    ap.add_argument("--borrow-track", default="",
                    help="RECORD ONLY: id of the other track the --init network was trained on (跨赛道起步). "
                         "Does not affect physics or reward; the run learns this map's line and its best time starts fresh")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=None,
                    help="discount per decision (default 0.997 at --repeat 2, scaled to the same horizon in seconds)")
    ap.add_argument("--lam", type=float, default=None,
                    help="GAE lambda per decision (default 0.95 at --repeat 2, scaled to the same horizon in seconds)")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--reverse-start", action="store_true",
                    help="new run: practice starts face backward, with reverse-biased initialization and warmup")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096,
                    help="decisions per minibatch; sequences of --seq-len decisions are drawn until it is full")
    ap.add_argument("--gru-hidden", type=int, default=256,
                    help="memory size of the actor's and the critic's GRU (--resume/--race keep the checkpoint's)")
    ap.add_argument("--seq-len", type=int, default=32,
                    help="decisions per training sequence: how far back the update follows the memory")
    ap.add_argument("--eval-every", type=int, default=20, help="rounds between timed races")
    ap.add_argument("--max-kl", type=float, default=0.03,
                    help="stop PPO minibatch updates for the round when approximate KL exceeds this value; 0 disables")
    ap.add_argument("--rollback-patience", type=int, default=3,
                    help="consecutive materially worse evaluations before restoring best.pt; 0 disables")
    ap.add_argument("--rollback-regression", type=float, default=0.03,
                    help="relative slowdown from best time that counts as a regression (minimum 2 seconds)")
    ap.add_argument("--explore", action="store_true",
                    help="exploration preset: allow larger policy changes, disable automatic rollback, and raise entropy")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-last", action="store_true",
                    help="with --resume, explicitly continue last.pt instead of the safer best.pt")
    ap.add_argument("--steer-choices", type=int, choices=(3, 4), default=None,
                    help="steering choices: 4 allows left+right (default for new runs and --init); --resume/--race keep the saved model's heads")
    ap.add_argument("--init", default="",
                    help="start from the network in this file (another run's best.pt or last.pt); counters start at zero")
    ap.add_argument("--race", action="store_true", help="only time a saved model: this run's best, or the file given with --init")
    ap.add_argument("--races", type=int, default=3, help="with --race: how many races, the first deterministic and the rest sampled")
    ap.add_argument("--ksv", default="",
                    help="with --race: save the first race as a ghost file the web client can import (ghost menu, import .ksv)")
    ap.add_argument("--ksv-look", default="",
                    help="a ghost file of the game whose kart and character the saved ghost wears (default: result_r01.ksv)")
    ap.add_argument("--ksv-name", default="AI", help="driver name shown on the saved ghost")
    ap.add_argument("--evolution", action=argparse.BooleanOptionalAction, default=True,
                    help="keep a KSV of every timed evaluation that beats this run's best (default: on)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--torch-threads", type=int, default=0,
                    help="PyTorch CPU threads (0 = automatic; useful for throughput benchmarks)")
    ap.add_argument("--inference-threads", type=int, default=0,
                    help="CPU threads for choosing actions (0 = same as --torch-threads)")
    ap.add_argument("--benchmark-copies", type=int, default=0, choices=(0, 1, 2, 4),
                    help="diagnostic: measure this many independent trainings together")
    ap.add_argument("--local-wall-penalty", type=float, default=0.0)
    ap.add_argument("--local-section-start", type=int, default=-1)
    ap.add_argument("--local-section-end", type=int, default=-1)
    ap.add_argument("--wall-speed-penalty", type=float, default=0.0,
                    help="metres of progress taken off for every km/h of speed lost in a decision that touches a wall "
                         "(0 = off). Unlike --wall-penalty it charges a hit by how hard it is: a head-on hit at 260 km/h "
                         "touches the wall for one decision only")
    ap.add_argument("--shortcut-reward", type=float, default=0.0,
                    help="metres of progress credited once when a native fork takes its shortest remaining branch "
                         "(0 = off)")
    ap.add_argument("--shortcut-penalty", type=float, default=0.0,
                    help="metres of progress charged once when a native fork takes another branch "
                         "(0 = off)")
    ap.add_argument("--shortcut-practice", type=float, default=0.0,
                    help="share of practice resets that start on a shortcut fork or its precursor (0 = off)")
    ap.add_argument("--shortcut-walls", action="store_true",
                    help="training-only: put invisible collision walls on the non-shortcut branch")
    ap.add_argument("--equal-branch-progress", action="store_true",
                    help="experimental for village_I02 only: score parallel paths equally at their merge")
    ap.add_argument("--ksv-reference", default="",
                    help="compact reference JSON made from a real KSV of this map")
    ap.add_argument("--ksv-time-reward", type=float, default=0.0,
                    help="extra metres per metre gained against the KSV at the same race time (0 = off)")
    ap.add_argument("--ksv-route-reward", type=float, default=0.0,
                    help="extra metres per metre driven near the KSV line (0 = off)")
    ap.add_argument("--ksv-start", type=float, default=0.0,
                    help="share of practice resets that begin in a moment of the KSV run: on its line, at its speed (0 = off)")
    ap.add_argument("--weak-start", type=float, default=0.0,
                    help="share of practice episodes that start shortly before the sections where this driver has been "
                         "losing the most time (walls, falls, rescues, stalls), 0–1; the reward is unchanged (0 = off)")
    ap.add_argument("--no-link", action="store_true",
                    help="禁止 Link: never begin a drift while 前进 has stayed down and the 小喷 of the drift before it is "
                         "still waiting (the drift key of such a decision is not pressed). Training, the timed races, the "
                         "AI driver and an exported 指法 all follow it; --resume and --race keep the checkpoint's setting")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                    help="compute device (default: CUDA when available, else the Apple GPU for the network update, else CPU)")
    ap.add_argument("--engine", choices=native_engine.ENGINES, default=os.environ.get("KART_ENGINE", "js"),
                    help="physics engine of the env processes: js (node env-server.mjs) or native (the C++ env server of "
                         "kart-native: the same results, several times faster; a race it cannot run uses js)")
    args = ap.parse_args()
    try:
        race_setting = race_options.normalize(args.mode, args.speed_version, args.speed_tier, args.kart_build)
    except ValueError as error:
        ap.error(str(error))
    args.kart_build = race_options.build_of(race_setting)  # the canonical code is what checkpoints compare
    if args.kart_build and args.kart == 0:
        ap.error("练习车不能改装；请用 --kart 选一辆车")

    # Preserve the distinction between the default and an explicitly selected
    # option so resume/race can inherit the checkpoint's observation layout.
    if args.finish_aware and "--finish-aware" not in sys.argv and "--no-finish-aware" not in sys.argv:
        args.finish_aware = None

    if args.resume_last and not args.resume:
        ap.error("--resume-last requires --resume")
    if args.repeat < 1:
        ap.error("--repeat must be at least 1")
    if args.pipeline < 1:
        ap.error("--pipeline must be at least 1")
    if args.seq_len < 1 or args.gru_hidden < 1:
        ap.error("--seq-len and --gru-hidden must be at least 1")
    if args.benchmark_copies:
        ap.error("--benchmark-copies measures train.py; it is not available in train_gru.py")
    if args.auto_load and (args.remote_workers or args.sim_for or args.race or args.benchmark_copies):
        ap.error("--auto-load requires a local training task")
    if args.auto_load and args.workers * args.envs != 192:
        ap.error("--auto-load requires 192 environments")
    apply_repeat_defaults(args)
    if args.max_kl < 0 or args.rollback_patience < 0 or args.rollback_regression < 0:
        ap.error("training protection thresholds must be non-negative")

    if args.explore:
        args.max_kl = max(args.max_kl, 0.1)
        args.rollback_patience = 0
        args.entropy = max(args.entropy, 0.03)

    if args.rules != RULES:
        ap.error(f"this package uses rules {RULES}; start a new job with --rules {RULES} and --init to reuse old weights")

    if args.benchmark_copies:
        from farm_benchmark import benchmark
        benchmark(args, HERE)
        return

    if args.inference_threads < 0:
        ap.error("--inference-threads must be zero or positive")

    if args.equal_branch_progress and virtual_walls.base_track(args.map) != "village_I02":
        ap.error("--equal-branch-progress is currently supported only for village_I02")

    if args.ksv_time_reward < 0 or args.ksv_route_reward < 0:
        ap.error("KSV reward weights must be zero or positive")
    if not 0 <= args.ksv_start <= 1:
        ap.error("--ksv-start must be between 0 and 1")
    if not 0 <= args.weak_start <= 1:
        ap.error("--weak-start must be between 0 and 1")
    if not args.ksv_reference and (args.ksv_time_reward > 0 or args.ksv_route_reward > 0 or args.ksv_start > 0):
        ap.error("--ksv-time-reward / --ksv-route-reward / --ksv-start need --ksv-reference")
    if args.ksv_reference:
        reference_path = Path(args.ksv_reference)
        if not reference_path.is_absolute():
            # The panel passes a 12-hex reference id; the file it stored is
            # either named after the id or prefixed with "ksv-ref-".
            added = HERE.parent / "farm"
            candidates = [CLIENT / reference_path, added / "pack" / reference_path,
                          added / "pack" / f"ksv-ref-{reference_path.name}.json",
                          added / "state" / "ksv-references" / f"{reference_path.name}.json"]
            reference_path = next((path for path in candidates if path.is_file()), None)
            if reference_path is None:
                ap.error("cannot find KSV reference, looked for: " +
                         ", ".join(str(path) for path in candidates))
        try:
            reference = json.loads(reference_path.read_text("utf-8"))
        except (OSError, ValueError) as error:
            ap.error(f"cannot read KSV reference {reference_path}: {error}")
        if (not isinstance(reference, dict)
                or str(reference.get("track", "")).lower() != virtual_walls.base_track(args.map).lower()):
            ap.error(f"KSV reference must be for {virtual_walls.base_track(args.map)}")
        if args.ksv_start > 0 and not reference.get("starts"):
            ap.error("--ksv-start needs a KSV reference with practice starts; make the reference again from the KSV")
        # A packed worker runs beside the reference file; a direct local run
        # needs its absolute path because env-server starts in the client dir.
        if not PACKED:
            args.ksv_reference = str(reference_path.resolve())
        print(f"KSV reference {reference.get('source') or reference_path.name}: {(reference.get('timeMs') or 0) / 1000:.3f} s, "
              f"practice starts {len(reference.get('starts') or [])} (share {args.ksv_start:g}), "
              f"line reward {args.ksv_route_reward:g}, pace reward {args.ksv_time_reward:g}", flush=True)

    name = args.name or f"{args.map}-gru"
    out = HERE / "runs" / name
    if args.sim_for:
        if args.sim_workers < 1:
            ap.error("--sim-for needs --sim-workers (the learner's --remote-workers)")
        out.mkdir(parents=True, exist_ok=True)
        prepare(args.map)
        serve_sims(args.sim_for, args.sim_workers, args.hours, out / "STOP")
        return
    if args.resume and args.init and not args.race:
        ap.error("use either --resume or --init, not both")
    # A stopped run's last update can be materially worse than its best timed race.
    # Resume from the best policy by default; using last.pt remains available as an explicit escape hatch.
    resume_checkpoint = (out / "last.pt" if args.resume_last or not (out / "best.pt").exists()
                        else out / "best.pt")
    checkpoint_path = (Path(args.init) if args.init else out / "best.pt") if args.race else (
        resume_checkpoint if args.resume and resume_checkpoint.exists() else Path(args.init) if args.init else None)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path else None
    if checkpoint is not None and checkpoint.get("arch") != "gru":
        ap.error(f"{checkpoint_path} is not a GRU checkpoint (train.py writes MLP ones); start a new GRU run")
    saved_heads = list(checkpoint["heads"]) if checkpoint is not None else None
    if checkpoint is not None:
        args.gru_hidden = int(checkpoint.get("gru_hidden", args.gru_hidden))
    saved_obs_dim = len(checkpoint["policy"]["obs_mean"]) if checkpoint is not None else None
    saved_finish = saved_obs_dim == 82
    if checkpoint is not None:
        if saved_obs_dim != 82:
            ap.error("checkpoint uses a retired observation layout; start a new 82-input run")
    if args.resume and checkpoint is not None and int(checkpoint.get("args", {}).get("repeat", BASE_REPEAT)) != args.repeat:
        ap.error("--resume must keep the checkpoint's --repeat; use --init and a new --name to change the decision rhythm")
    if args.resume and checkpoint is not None \
            and race_options.from_args(["--mode", checkpoint.get("args", {}).get("mode", race_options.DEFAULT_MODE),
                                        "--speed-version", checkpoint.get("args", {}).get(
                                            "speed_version", race_options.DEFAULT_VERSION),
                                        "--speed-tier", checkpoint.get("args", {}).get(
                                            "speed_tier", race_options.DEFAULT_TIER),
                                        "--kart-build", checkpoint.get("args", {}).get("kart_build", "")]) != race_setting:
        ap.error("--resume must keep the checkpoint's mode, speed and kart build; use --init and a new --name to change them")
    if checkpoint is not None and (args.resume or args.race):
        # 禁止 Link belongs to the model: a run goes on the way it was trained, and a model is timed the way it drives.
        saved_no_link = checkpoint.get("args", {}).get("no_link") is True
        if args.resume and args.no_link != saved_no_link:
            ap.error("--resume must keep the checkpoint's --no-link setting; use --init and a new --name to change it")
        args.no_link = saved_no_link
        if args.resume and args.finish_aware is not None and args.finish_aware != saved_finish:
            ap.error("--resume must retain checkpoint observations; use --init and a new --name")
        args.finish_aware = True
    elif args.finish_aware is None:
        args.finish_aware = True
    args.steer_choices = args.steer_choices or (saved_heads[0] if saved_heads and (args.resume or args.race) else HEADS[0])
    heads = [args.steer_choices, *HEADS[1:]]
    if saved_heads and (args.resume or args.race) and saved_heads != heads:
        ap.error("--resume/--race must keep the saved action heads; expand with --init and a new --name")
    if not args.race and not args.resume and any((out / file).exists() for file in ("last.pt", "best.pt")):
        ap.error("this run already has a checkpoint; use --resume to keep it, or a new --name to start/expand a run")
    if checkpoint is not None and saved_heads != heads:
        ap.error(f"cannot load action heads {saved_heads} as {heads}: the GRU trainer does not expand steering")
    weights = checkpoint["policy"] if checkpoint is not None else None
    if args.resume and (out / "config.json").is_file():
        previous = json.loads((out / "config.json").read_text())
        if previous.get("equal_branch_progress", False) != args.equal_branch_progress:
            ap.error("cannot change --equal-branch-progress on resume; use --init and a new --name")
    out.mkdir(parents=True, exist_ok=True)
    track, about = prepare(args.map)
    Worker.engine = args.engine
    try:
        virtual_wall_file = virtual_walls.wall_file(args.map)
    except FileNotFoundError as error:
        ap.error(str(error))
    try:
        args.profile_digest = kart_profile_digest(args.kart)
        # A packed copy has no catalog: there the env server alone refuses a build the kart cannot have.
        if args.kart_build and kart_build.catalog(CLIENT):
            kart_build.check(args.kart_build, kart_build.kart_capability(CLIENT, args.kart), args.kart)
    except ValueError as error:
        ap.error(str(error))
    if args.resume and checkpoint is not None:
        error = resume_configuration_error(checkpoint.get("args", {}), vars(args))
        if error:
            ap.error(error)
    args.laps = args.laps or int(about["laps"])
    device = choose_device(args.device, racing=args.race)
    # On the Apple GPU every call costs a fixed fraction of a millisecond whatever the batch: choosing
    # actions for a few dozen karts is about three times slower there than on the CPU, while the
    # 4096-sample update is faster. So the work is split: a CPU copy of the policy drives, the GPU copy learns.
    split = device.type == "mps"
    # The GPU does the maths when there is one; without it the learner needs the cores itself.
    # Several env-server processes already consume most CPU cores; more learner threads
    # only add contention. 5700X's CPU-only sweet spot was retested at 5 threads;
    # other CPU machines keep the conservative 4-thread ceiling.
    cpu_default = 4
    torch_threads = args.torch_threads or (2 if device.type in ("cuda", "mps") else max(2, min(cpu_default, (os.cpu_count() or 4) // 2)))
    inference_threads = args.inference_threads or torch_threads
    torch.set_num_threads(torch_threads)
    torch.manual_seed(args.seed)

    look = Path(args.ksv_look) if args.ksv_look else CLIENT / "result_r01.ksv"
    ghost = None
    if args.race and args.ksv:
        ghost = {**os.environ, "KART_KSV": str(Path(args.ksv).resolve()), "KART_KSV_LOOK": str(look.resolve()),
                 "KART_KSV_NAME": args.ksv_name, "KART_KSV_KART": str(args.kart)}
    if args.evolution and not args.race and not look.is_file():
        print(f"WARNING evolution recordings disabled: look file not found: {look}", flush=True)
        args.evolution = False
    def make_eval_env(record=None, record_name="AI"):
        record_env = None
        if record is not None:
            record_env = {**os.environ, "KART_KSV": str(Path(record).resolve()), "KART_KSV_LOOK": str(look.resolve()),
                          "KART_KSV_NAME": record_name, "KART_KSV_KART": str(args.kart)}
        return VecEnv([Worker(track, 1, 999, "eval", args.repeat, int(300 / (args.repeat * TICK_S)), 1, args.laps,
                              local_wall_penalty=args.local_wall_penalty,
                              local_section_start=args.local_section_start, local_section_end=args.local_section_end,
                              kart=args.kart, env=ghost if record is None else record_env,
                              equal_branch_progress=args.equal_branch_progress,
                              steer_choices=args.steer_choices, finish_aware=args.finish_aware,
                              finish_drift_guard=args.finish_drift_guard, shortcut_reward=args.shortcut_reward,
                              shortcut_penalty=args.shortcut_penalty, shortcut_practice=args.shortcut_practice,
                              shortcut_walls=args.shortcut_walls, race=race_setting, no_link=args.no_link,
                              virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "")])

    eval_env = make_eval_env()
    policy = GRUPolicy(eval_env.obs_dim, hidden=args.gru_hidden, heads=heads, reverse_start=args.reverse_start and checkpoint is None).to(device)
    if weights is not None:
        weights = observation_weights(weights, eval_env.obs_dim, expand=not args.resume)
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    state = {"steps": 0, "rounds": 0, "best": None, "farthest_m": 0.0, "ret_var": 1.0, "ret_count": 1e-4}

    if args.race:
        if inference_threads != torch_threads:
            torch.set_num_threads(inference_threads)
        policy.load_state_dict(weights)
        for label, det in [("deterministic", True), *[("sampled", False)] * (args.races - 1)]:
            try:
                outcome, seconds, progress, did = race(policy, eval_env, device, det, args.repeat)
            except InterruptedError as error:
                print(f"RESULT map={args.map} laps={args.laps} {label}: outcome=truncated time=unknown progress=unknown {error}", flush=True)
                eval_env.close()
                raise SystemExit(1)
            print(f"RESULT map={args.map} laps={args.laps} {label}: outcome={outcome} time={seconds:.2f} s progress={progress:.0f} m {did}", flush=True)
        eval_env.close()
        return

    if args.init:
        ckpt = checkpoint
        policy.load_state_dict(weights)
        # Keep the reward scale the network's value estimates were learned with.
        state.update({key: ckpt["state"][key] for key in ("ret_var", "ret_count")})
        print(f"started from {args.init}: {ckpt['state']['steps']} decisions, best race {ckpt['state']['best']} s", flush=True)
        if saved_heads != heads:
            print("expanded steering from 3 to 4 choices: original action IDs and deterministic choices preserved; left+right starts with low probability", flush=True)
    if args.resume and checkpoint is not None:
        ckpt = checkpoint
        policy.load_state_dict(weights)
        optim.load_state_dict(ckpt["optim"])
        state.update(ckpt["state"])
        print(f"resumed from {checkpoint_path.name} at {state['steps']} decisions, best={state['best']}", flush=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))

    def make_worker(i, remote=None):
        return Worker(track, args.envs, args.seed * 100 + i, "train", args.repeat, args.episode_steps, args.official, args.laps,
                      args.gauge_reward, args.flying_start, args.wall_penalty, args.start_section, kart=args.kart,
                      finish_aware=args.finish_aware,
                      finish_drift_guard=args.finish_drift_guard,
                      local_wall_penalty=args.local_wall_penalty, local_section_start=args.local_section_start,
                      local_section_end=args.local_section_end, equal_branch_progress=args.equal_branch_progress,
                      wall_speed_penalty=args.wall_speed_penalty, steer_choices=args.steer_choices,
                      mini_boost_reward=args.mini_boost_reward,
                      low_speed_exceed_reward=args.low_speed_exceed_reward,
                      reverse_start=args.reverse_start, shortcut_reward=args.shortcut_reward,
                      shortcut_penalty=args.shortcut_penalty, shortcut_practice=args.shortcut_practice,
                      shortcut_walls=args.shortcut_walls, race=race_setting,
                      ksv_reference=args.ksv_reference, ksv_time_reward=args.ksv_time_reward,
                      ksv_route_reward=args.ksv_route_reward, ksv_start=args.ksv_start, weak_start=args.weak_start,
                      no_link=args.no_link,
                      virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "", remote=remote)

    remote = accept_remote(args.remote_port, args.remote_workers, args.remote_wait, out / "STOP") if args.remote_workers else []
    env = VecEnv([make_worker(i) for i in range(args.workers)] +
                 [make_worker(args.workers + i, connection) for i, connection in enumerate(remote)])
    B, T, D = env.total, args.rollout, env.obs_dim
    groups = pipeline_groups(len(env.workers), args.pipeline)
    spans = [(lo * env.n, hi * env.n) for lo, hi in groups]
    print(f"map={args.map} track={track} lapLength={env.lap_length:.0f} m envs={B} obsDim={D} device={device} "
          f"engine={'+'.join(sorted(Worker.engines_used)) or 'js'} "
          f"decision={args.repeat * TICK_S * 1000:.0f} ms "
          f"race={race_options.label(*race_setting)} "
          f"actions={args.steer_choices * 24} heads={heads} "
          f"threads={torch_threads} inferenceThreads={inference_threads} pipeline={len(groups)} "
          f"remoteWorkers={len(remote)}", flush=True)

    def save(path):
        temporary = path.with_suffix(".tmp")
        policy_state, optim_state = policy.state_dict(), optim.state_dict()
        if split:  # keep checkpoints loadable on computers without an Apple GPU
            policy_state, optim_state = to_cpu(policy_state), to_cpu(optim_state)
        torch.save({"policy": policy_state, "optim": optim_state, "state": state, "args": vars(args), "heads": heads,
                    "arch": "gru", "gru_hidden": args.gru_hidden}, temporary)
        temporary.replace(path)

    csv_path = out / "progress.csv"
    new_csv = not csv_path.exists()
    csv_file = csv_path.open("a", newline="")
    log = csv.writer(csv_file)
    if new_csv:
        log.writerow(["round", "decisions", "hours", "fps", "episode_m_per_s", "episode_m", "fell", "stalled",
                      "entropy", "kl", "value_loss", "race_outcome", "race_s", "race_m", "best_s"])

    returns_acc = np.zeros(B, dtype=np.float64)
    # The random warm-up drive is acting too: with a split device it stays on the CPU.
    warm_device = torch.device("cpu") if split else device
    obs = torch.from_numpy(env.reset()).to(warm_device)
    if state["steps"] == 0:
        # Standing starts alone make a useless normaliser (every speed is zero): drive a little first.
        warm = [obs]
        for _ in range(150):
            action = torch.stack([torch.randint(0, h, (B,), device=warm_device) for h in heads], -1)
            warm_accel = 2 if args.reverse_start else 1
            action[:, 1] = torch.where(torch.rand(B, device=warm_device) < 0.8, warm_accel, action[:, 1])
            obs = torch.from_numpy(env.step(encode(action))[0]).to(warm_device)
            warm.append(obs)
        policy.update_norm(torch.cat(warm).to(device))
        obs = torch.from_numpy(env.reset()).to(warm_device)
    # With --async-update a CPU copy of the policy drives the next round while a thread updates the network.
    # A split device always drives with a CPU copy, refreshed after every update.
    separate_actor = args.async_update or split
    act_device = torch.device("cpu") if separate_actor else device
    actor = copy.deepcopy(policy).to(act_device) if separate_actor else policy
    obs = obs.to(act_device)
    # Each race's memory, carried across rounds; it is reset only where a race ends.
    L = args.seq_len
    chunks = -(-T // L)
    hidden = actor.initial_state(B, act_device)
    if args.async_update:
        torch.set_num_threads(max(torch_threads, inference_threads))
    pending = None

    def learn(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, last_value, h_buf):
        """GAE, then the PPO epochs over sequences of --seq-len decisions replayed through the GRU."""
        gae_device = rew_buf.device if split else device
        rew_buf, done_buf, val_buf, last_value = (x.to(gae_device) for x in (rew_buf, done_buf, val_buf, last_value))
        adv = torch.zeros(T, B, device=gae_device)
        gae = torch.zeros(B, device=gae_device)
        for t in reversed(range(T)):
            next_value = last_value if t == T - 1 else val_buf[t + 1]
            alive = 1 - done_buf[t]
            delta = rew_buf[t] + args.gamma * next_value * alive - val_buf[t]
            gae = delta + args.gamma * args.lam * alive * gae
            adv[t] = gae
        ret = adv + val_buf
        # A new race begins at the decision after one that ended: there the replay empties the memory, as acting did.
        first = torch.zeros(T, B, device=gae_device)
        first[1:] = done_buf[:-1]
        obs_buf, act_buf, logp_buf, adv, ret, first, h_buf = (
            x.to(device) for x in (obs_buf, act_buf, logp_buf, adv, ret, first, h_buf))

        seq_obs, seq_act, seq_logp, seq_adv, seq_ret, seq_first = (
            to_sequences(x, L) for x in (obs_buf, act_buf, logp_buf, adv, ret, first))
        mask = to_sequences(torch.ones(T, B, device=device), L)  # 0 on the padding of the last sequence
        h0 = h_buf.transpose(0, 1).reshape(2, chunks * B, -1)    # same column order as to_sequences
        per_batch = max(1, args.minibatch // L)

        def masked_mean(x, m, count):
            return (x * m).sum() / count

        kls, v_losses, entropies = [], [], []
        kl_stopped = False
        perm_device = torch.device("cpu") if split else device
        for _ in range(args.epochs):
            for idx in torch.randperm(chunks * B, device=perm_device).to(device).split(per_batch):
                m = mask[:, idx]
                count = m.sum()
                logp, entropy, value = policy.evaluate(seq_obs[:, idx], seq_act[:, idx], h0[:, idx], seq_first[:, idx])
                a = seq_adv[:, idx]
                a_mean = masked_mean(a, m, count)
                a_std = masked_mean((a - a_mean) ** 2, m, count).sqrt()
                a = (a - a_mean) / (a_std + 1e-8)
                ratio = (logp - seq_logp[:, idx]).exp()
                pi_loss = -masked_mean(torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a), m, count)
                v_loss = 0.5 * masked_mean((value - seq_ret[:, idx]).pow(2), m, count)
                ent = masked_mean(entropy, m, count)
                loss = pi_loss + 0.5 * v_loss - args.entropy * ent
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optim.step()
                with torch.no_grad():
                    updated_logp = policy.evaluate(seq_obs[:, idx], seq_act[:, idx], h0[:, idx], seq_first[:, idx])[0]
                    log_ratio = updated_logp - seq_logp[:, idx]
                    approx_kl = masked_mean(log_ratio.exp() - 1 - log_ratio, m, count).item()
                kls.append(approx_kl); v_losses.append(v_loss.item()); entropies.append(ent.item())
                if args.max_kl and approx_kl > args.max_kl:
                    kl_stopped = True
                    break
            if kl_stopped:
                break
        policy.update_norm(obs_buf.reshape(T * B, D))
        return kls, v_losses, entropies

    started = time.time()
    barrier = os.environ.get("KART_BENCH_BARRIER")
    if barrier:
        (out / "READY").touch()
        while not Path(barrier).exists():
            if (out / "STOP").exists():
                env.close()
                eval_env.close()
                return
            time.sleep(0.1)
        started = time.time()
    deadline = started + args.hours * 3600
    load_generation = 0
    load_failed = False
    load_skip_sample = False
    load_publish_warned = False

    def publish_load(fps=None, evaluating=False):
        nonlocal load_publish_warned
        if args.auto_load:
            if not write_json_best_effort(out / "load-status.json", {"generation": load_generation,
                "workers": args.workers, "envs": args.envs, "round": state["rounds"],
                "sample": time.time(), "fps": fps, "evaluating": evaluating,
                "failed": load_failed}) and not load_publish_warned:
                print("WARNING load-status update skipped (file busy); training continues", flush=True)
                load_publish_warned = True

    while time.time() < deadline and not (out / "STOP").exists():
        if args.auto_load:
            try:
                request = json.loads((out / "load-request.json").read_text("utf-8"))
            except (OSError, ValueError):
                request = {}
            generation, processes = request.get("generation"), request.get("workers")
            if (type(generation) is int and generation != load_generation
                    and type(processes) is int and processes in (1, 2, 3, 4, 6, 8, 12, 16, 24)
                    and request.get("envs") == 192 // processes):
                load_generation = generation
                load_skip_sample = True
                load_failed = False
                if processes != args.workers:
                    # Drain the asynchronous update before touching the pool. B,
                    # model, Adam state, round count and deadline stay unchanged.
                    if pending is not None:
                        pending.join()
                        pending = None
                        actor.load_state_dict(policy.state_dict())
                    old_workers, old_envs = args.workers, args.envs
                    env.close()
                    args.workers, args.envs = processes, 192 // processes

                    def rebuild():
                        workers = []
                        try:
                            for i in range(args.workers):
                                workers.append(make_worker(i))
                            pool = VecEnv(workers)
                            observations = torch.from_numpy(pool.reset()).to(act_device)
                            return pool, observations
                        except BaseException:
                            for worker in workers:
                                worker.close()
                            raise
                    try:
                        env, obs = rebuild()
                        load_failed = False
                    except (OSError, RuntimeError, ValueError, SystemExit) as error:
                        print(f"LOAD failed {processes} processes: {error}; restoring {old_workers}", flush=True)
                        args.workers, args.envs = old_workers, old_envs
                        env, obs = rebuild()
                        load_failed = True
                    returns_acc = np.zeros(B, dtype=np.float64)
                    hidden = actor.initial_state(B, act_device)
                    groups = pipeline_groups(len(env.workers), args.pipeline)
                    spans = [(lo * env.n, hi * env.n) for lo, hi in groups]
                    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
                    print(f"LOAD generation={generation} workers={args.workers} envs={args.envs} "
                          f"tasks={request.get('tasks')} model/optimizer retained; simulations reset", flush=True)
                publish_load()
        round_start, sim_s = time.time(), 0.0
        cpu_start = system_cpu_times()
        if not args.async_update and inference_threads != torch_threads:
            torch.set_num_threads(inference_threads)
        ep_m, ep_s, outcomes = [], [], np.zeros(len(OUTCOMES))
        obs_buf = torch.empty(T, B, D, device=act_device)
        act_buf = torch.empty(T, B, len(heads), dtype=torch.long, device=act_device)
        logp_buf, rew_buf, done_buf, val_buf = (torch.empty(T, B, device=act_device) for _ in range(4))
        # The memory each race had at the first decision of every sequence, where the update replays it from.
        h_buf = torch.empty(chunks, 2, B, args.gru_hidden, device=act_device)

        def launch(group, t, current):
            # Choose and send one group's actions; the other groups keep simulating meanwhile.
            lo, hi = spans[group]
            if t % L == 0:
                h_buf[t // L, :, lo:hi] = hidden[:, lo:hi]
            action, logp, value, hidden[:, lo:hi] = actor.act(current, hidden[:, lo:hi])
            obs_buf[t, lo:hi], act_buf[t, lo:hi], logp_buf[t, lo:hi], val_buf[t, lo:hi] = current, action, logp, value
            env.send_actions(encode(action), *groups[group])

        for group, (lo, hi) in enumerate(spans):
            launch(group, 0, obs[lo:hi])
        for t in range(T):
            next_obs = torch.empty_like(obs)
            tail = np.empty((B, 6), dtype=np.float32)
            bootstrap = []
            for group, (lo, hi) in enumerate(spans):
                tick = time.time()
                part_nxt, part_final, tail[lo:hi] = env.receive(*groups[group])
                sim_s += time.time() - tick
                part_cut = np.nonzero(tail[lo:hi, 1] == 2)[0]
                if len(part_cut):  # time limit: the race would have gone on, so bootstrap from the last state
                    cut_rows = torch.as_tensor(lo + part_cut, device=act_device)
                    bootstrap.append((lo + part_cut, actor.value(torch.from_numpy(part_final[part_cut]).to(act_device),
                                                                 hidden[:, cut_rows])))
                part_done = np.nonzero(tail[lo:hi, 1] != 0)[0]
                if len(part_done):  # those karts start a new race: it begins with an empty memory
                    hidden[:, torch.as_tensor(lo + part_done, device=act_device)] = 0
                current = torch.from_numpy(part_nxt).to(act_device)
                next_obs[lo:hi] = current
                if t + 1 < T:
                    launch(group, t + 1, current)
            reward, done = tail[:, 0].astype(np.float64), tail[:, 1]
            # Scale rewards by the running spread of discounted returns so value targets stay O(1).
            returns_acc = returns_acc * args.gamma + reward
            batch_var, n = returns_acc.var(), B
            total = state["ret_count"] + n
            state["ret_var"] = (state["ret_var"] * state["ret_count"] + batch_var * n) / total
            state["ret_count"] = total
            scaled = torch.from_numpy(reward / (state["ret_var"] ** 0.5 + 1e-8)).float().to(act_device)
            ended = np.nonzero(done)[0]
            if len(ended):
                returns_acc[ended] = 0
                for i in ended:
                    seconds = tail[i, 4] * args.repeat * TICK_S
                    ep_m.append(tail[i, 3]); ep_s.append(seconds); outcomes[int(tail[i, 2])] += 1
            for cut, cut_value in bootstrap:
                scaled[cut] += args.gamma * cut_value
            rew_buf[t] = scaled
            done_buf[t] = torch.from_numpy((done != 0).astype(np.float32)).to(act_device)
            obs = next_obs

        last_value = actor.value(obs, hidden)
        samples = (obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, last_value, h_buf)
        update_start = time.time()
        if args.async_update:
            # Collect the update that ran while this round drove; this round's starts after timing and evaluation.
            kls, v_losses, entropies = pending.join() if pending is not None else ([], [], [])
            pending = None
        else:
            if inference_threads != torch_threads:
                torch.set_num_threads(torch_threads)
            # macOS frees what Apple GPU calls leave behind only when their thread ends: on the main thread
            # that piles up round after round (about 0.1 MB each), so the update runs on a thread of its own.
            kls, v_losses, entropies = Background(learn, *samples).join() if split else learn(*samples)
        if split:
            # The CPU copy drives the timed race below and, without --async-update, the next round.
            actor.load_state_dict(policy.state_dict())
        state["steps"] += T * B
        state["rounds"] += 1
        round_s = time.time() - round_start
        update_s = time.time() - update_start
        fps = T * B / round_s
        hours = (time.time() - started) / 3600
        speed = float(np.sum(ep_m) / max(np.sum(ep_s), 1e-6)) if ep_m else 0.0
        episodes = max(1, len(ep_m))
        row = [state["rounds"], state["steps"], f"{hours:.3f}", f"{fps:.0f}", f"{speed:.2f}", f"{np.mean(ep_m) if ep_m else 0:.0f}",
               f"{outcomes[2] / episodes:.2f}", f"{(outcomes[3] + outcomes[4]) / episodes:.2f}",
               f"{average(entropies):.3f}", f"{average(kls):.4f}", f"{average(v_losses):.4f}"]
        line = (f"round {state['rounds']:4d} decisions={state['steps'] / 1e6:6.2f}M fps={fps:6.0f} speed={speed * 3.6:5.1f} km/h "
                f"episode={np.mean(ep_m) if ep_m else 0:5.0f} m fell={outcomes[2] / episodes:.2f} stalled={(outcomes[3] + outcomes[4]) / episodes:.2f} "
                f"entropy={average(entropies):.2f} kl={average(kls):.4f} "
                # Where the round went: the kart simulation, the network update; the rest is choosing actions.
                f"| sim={sim_s / round_s:.0%} update={update_s / round_s:.0%}")
        cpu_end = system_cpu_times()
        if cpu_start and cpu_end and cpu_end[1] > cpu_start[1]:
            load = 1 - (cpu_end[0] - cpu_start[0]) / (cpu_end[1] - cpu_start[1])
            line += f" machineCpu={max(0, min(1, load)):.0%}"
        if state["rounds"] % args.eval_every == 0:
            if inference_threads != torch_threads:
                torch.set_num_threads(inference_threads)
            save(out / "last.pt")
            # The replay command reruns the network from a checkpoint.  Keep the
            # exact weights this evaluation used so a replay of "the last race"
            # reproduces that race instead of whatever the network looks like now.
            snapshot = out / "eval.tmp"
            shutil.copyfile(out / "last.pt", snapshot)
            snapshot.replace(out / "eval.pt")
            publish_load(evaluating=True)
            print(f"EVAL round={state['rounds']} starting", flush=True)
            record = None
            if args.evolution:
                record = out / "records" / f".pending-{state['rounds']}.ksv"
                record.parent.mkdir(parents=True, exist_ok=True)
                record.unlink(missing_ok=True)
                eval_env.close()
                eval_env = make_eval_env(record, f"R{state['rounds']}")
            try:
                det = race(actor if split else policy, eval_env, act_device if split else device, True, args.repeat, out / "STOP")
            except InterruptedError as error:
                print(f"EVAL round={state['rounds']} interrupted: {error}", flush=True)
                if record is not None:
                    record.unlink(missing_ok=True)
                eval_env.close()
                if (out / "STOP").exists():
                    break
                eval_env = make_eval_env()
                det = ("truncated", 0.0, 0.0, str(error))
            improved = det[0] == "finished" and (state["best"] is None or det[1] < state["best"])
            if improved:
                state["best"] = det[1]
                state["regression_evals"] = 0
                save(out / "best.pt")
            if record is not None:
                try:
                    if improved and record.is_file():
                        final = record.with_name(f"{state['rounds']:05d}-{det[1]:.3f}s.ksv")
                        record.replace(final)
                        final.with_suffix(".json").write_text(json.dumps({
                            "round": state["rounds"], "steps": state["steps"], "hours": round(hours, 3),
                            "seconds": det[1], "progress": det[2], "outcome": det[0], "driver": det[3],
                            "track": track, "kart": args.kart, "repeat": args.repeat, "rules": RULES,
                            "race": race_options.label(*race_setting), "model": "best.pt",
                            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                        }, ensure_ascii=False, indent=2), "utf-8")
                        line += f"\nEVOLUTION saved {final.name} ({det[1]:.3f} s)"
                    else:
                        record.unlink(missing_ok=True)
                except OSError as error:
                    print(f"WARNING evolution record not saved: {error}", flush=True)
            record_farthest(state, det[2], lambda: save(out / "farthest.pt"))
            if not improved and state["best"] is not None and args.rollback_patience:
                regressed = materially_regressed(det[0], det[1], state["best"], args.rollback_regression)
                state["regression_evals"] = state.get("regression_evals", 0) + 1 if regressed else 0
                if state["regression_evals"] >= args.rollback_patience and (out / "best.pt").is_file():
                    best_ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
                    policy.load_state_dict(best_ckpt["policy"])
                    if split:
                        actor.load_state_dict(policy.state_dict())
                    # Discard Adam's momentum from the degraded policy and reduce the update size.
                    reduced_lr = min(group["lr"] for group in optim.param_groups) * 0.5
                    optim = torch.optim.Adam(policy.parameters(), lr=reduced_lr, eps=1e-5)
                    state["ret_var"] = best_ckpt["state"].get("ret_var", state["ret_var"])
                    state["ret_count"] = best_ckpt["state"].get("ret_count", state["ret_count"])
                    state["regression_evals"] = 0
                    line += (f"\nROLLBACK restored best.pt after {args.rollback_patience} regressed evaluations; "
                             f"next learning rate={reduced_lr:g}")
            save(out / "last.pt")
            row += [det[0], f"{det[1]:.2f}", f"{det[2]:.0f}", state["best"] or ""]
            line += (f"\nRACE round={state['rounds']} hours={hours:.2f} {det[0]} {det[1]:.2f} s ({det[2]:.0f} m) {det[3]} | best={state['best']}")
        else:
            row += ["", "", "", state["best"] or ""]
        log.writerow(row)
        csv_file.flush()
        print(line, flush=True)
        # A completed evaluation isn't a throughput sample. Its restart can
        # perturb the next round, which is handled by the controller's warm-up.
        if state["rounds"] % args.eval_every == 0:
            load_skip_sample = True
        elif load_skip_sample:
            load_skip_sample = False
        else:
            publish_load(fps)
        if args.async_update:
            actor.load_state_dict(policy.state_dict())
            pending = Background(learn, *samples)

    if pending is not None:
        pending.join()
    save(out / "last.pt")
    csv_file.close()
    print(f"RESULT stopped after {state['steps']} decisions, {state['rounds']} rounds, best race {state['best']} s", flush=True)
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

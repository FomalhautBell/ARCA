"""Archive verified training checkpoints at sparse optimizer-step milestones.

This watches the running trainer's append-only log. It does not modify or
interrupt the trainer, and it opens latest.pt only after the trainer reports
that an atomic checkpoint replacement has finished.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import time
from pathlib import Path

import torch


def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def record(path: Path, event: dict) -> None:
    with path.open('a', buffering=1) as fh:
        fh.write(json.dumps({'at_utc': utc_now(), **event}) + '\n')


def checkpoint_step(path: Path) -> int:
    # mmap avoids reading the approximately 1 GB tensor payload just to
    # inspect the saved optimizer step.
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    return int(state['step'])


def archive(latest: Path, destination: Path, step: int, audit: Path) -> None:
    if destination.exists():
        saved_step = checkpoint_step(destination)
        if saved_step != step:
            raise ValueError(f'{destination} holds step {saved_step}, expected {step}')
        record(audit, {'event': 'already_archived', 'step': step,
                       'path': str(destination)})
        return
    tmp = destination.with_name(destination.name + f'.tmp.{os.getpid()}')
    try:
        shutil.copyfile(latest, tmp)
        saved_step = checkpoint_step(tmp)
        if saved_step != step:
            raise ValueError(f'checkpoint changed before archiving: '
                             f'got step {saved_step}, expected {step}')
        os.replace(tmp, destination)
        record(audit, {'event': 'archived', 'step': step,
                       'path': str(destination), 'bytes': destination.stat().st_size})
    finally:
        tmp.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    audit = args.out / 'archive_events.jsonl'
    milestones = set(range(args.first, args.last + 1, args.interval))
    record(audit, {'event': 'watcher_started', 'pid': os.getpid(),
                   'host': socket.gethostname(), 'milestones': sorted(milestones)})
    print(json.dumps({'event': 'watcher_started', 'pid': os.getpid(),
                      'milestones': sorted(milestones)}), flush=True)
    # The watcher starts before the first milestone, so old log events are
    # history. Read new lines from the append-only log as they arrive.
    with args.log.open('r') as fh:
        fh.seek(0, os.SEEK_END)
        while milestones:
            line = fh.readline()
            if not line:
                time.sleep(args.poll_seconds)
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get('event') != 'checkpoint':
                continue
            step = int(event['step'])
            if step not in milestones:
                continue
            destination = args.out / f'step_{step:06d}.pt'
            try:
                archive(args.latest, destination, step, audit)
            except Exception as exc:
                record(audit, {'event': 'archive_failed', 'step': step,
                               'error': f'{type(exc).__name__}: {exc}'})
                raise
            milestones.remove(step)
            print(json.dumps({'event': 'archived', 'step': step,
                              'path': str(destination)}), flush=True)
    record(audit, {'event': 'watcher_complete'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--log', type=Path, required=True)
    p.add_argument('--latest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--first', type=int, default=50_000)
    p.add_argument('--last', type=int, default=190_000)
    p.add_argument('--interval', type=int, default=20_000)
    p.add_argument('--poll-seconds', type=float, default=1.0)
    run(p.parse_args())

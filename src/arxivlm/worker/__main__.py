"""CLI entry point for ``uv run python -m arxivlm.worker``."""

from __future__ import annotations

import argparse
import asyncio
import signal
from collections.abc import Sequence

from arxivlm.core.config import get_settings
from arxivlm.core.logging import configure_logging, get_logger
from arxivlm.db.session import dispose_engine
from arxivlm.worker.tasks import process_pending_crawl_jobs, run_due_watches, run_worker_loop

logger = get_logger(__name__)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="arxivLM background crawl & watch worker")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process pending crawl jobs and due watches once, then exit.",
    )
    parser.add_argument(
        "--watch-due",
        action="store_true",
        help="Run due watched queries once and exit.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=30.0,
        help="Polling interval in seconds for continuous worker mode (default: 30.0).",
    )
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> int:
    cfg = get_settings()
    configure_logging(cfg.log_level, json_logs=cfg.json_logs)
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        if args.watch_due:
            runs = await run_due_watches(settings=cfg)
            logger.info("worker_watch_due_finished", runs_count=len(runs))
            return 0

        if args.once:
            crawls = await process_pending_crawl_jobs(settings=cfg)
            runs = await run_due_watches(settings=cfg)
            logger.info(
                "worker_once_finished",
                crawl_jobs_count=len(crawls),
                watch_runs_count=len(runs),
            )
            return 0

        await run_worker_loop(
            poll_interval_seconds=args.poll_interval,
            stop_event=stop_event,
            settings=cfg,
        )
        return 0
    finally:
        await dispose_engine()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the arxivLM background worker CLI."""
    args = _parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())

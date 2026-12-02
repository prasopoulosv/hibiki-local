"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import webbrowser

from . import checks, config, dashboard, env, hosted, install, procs, tui, ui
from .system import has_gpu, resolve


def _gpu_from_args(args: argparse.Namespace) -> bool:
    env.load()
    return not args.no_gpu and has_gpu()


def cmd_check(args: argparse.Namespace) -> int:
    gpu = _gpu_from_args(args) and procs.has_generation_for_persona()
    report = checks.run(gpu=gpu)
    checks.print_report(report, verbose=args.verbose)
    return 0 if report.ok else 1


def cmd_setup(args: argparse.Namespace) -> int:
    gpu = _gpu_from_args(args) and procs.has_generation_for_persona()
    install.setup(gpu=gpu, skip_models=args.skip_models)

    report = checks.run(gpu=gpu)
    checks.print_report(report, verbose=args.verbose)
    if report.ok:
        ui.info("Setup complete. Start everything with: python hibiki.py run")
        return 0
    ui.info("Setup finished, but the checks above still need attention.")
    return 1


def cmd_models(args: argparse.Namespace) -> int:
    env.load()
    install.download_models()
    return 0


def cmd_video_preview(args: argparse.Namespace) -> int:
    project = config.ROOT / "generation" / "low_vram"
    voice = ["--group", "voice"] if args.text else []
    command = ["uv", "run", "--locked", "--project", str(project), "--python", "3.12",
               *voice, "python", str(project / "preview.py")]
    for option in ("device", "adapter", "seconds", "output", "text", "language"):
        if (value := getattr(args, option)) is not None:
            command.extend((f"--{option}", str(value)))
    try:
        return subprocess.run(resolve(command)).returncode
    except FileNotFoundError:
        raise ui.Abort("Install uv to run the low-VRAM video preview.") from None


def cmd_key(args: argparse.Namespace) -> int:
    from . import app
    return app.main(no_gpu=args.no_gpu, page="/#key")


def cmd_soft_reset(args: argparse.Namespace) -> int:
    """Forget the API keys and keep everything else (personas, installs, models)."""
    from . import keys
    keys.clear()
    ui.info("API keys removed. Personas, installed parts and models are kept.")
    ui.info("Add a key again with: python hibiki.py key")
    return 0


def cmd_setup_persona(args: argparse.Namespace) -> int:
    return cmd_new_persona(args)


def cmd_app(args: argparse.Namespace) -> int:
    from . import app

    return app.main(no_gpu=args.no_gpu)


def cmd_new_persona(args: argparse.Namespace) -> int:
    from . import app
    return app.main(no_gpu=args.no_gpu, page="/#persona")


def cmd_go(args: argparse.Namespace) -> int:
    """The CLI and desktop shortcut use the same continuous setup page."""
    if args.skip_models:
        args.no_gpu = True
    return cmd_app(args)


def cmd_pack(args: argparse.Namespace) -> int:
    install.pack()
    ui.info("Copy this folder and the archive to the other machine, then run: python hibiki.py setup")
    return 0


def run_services(gpu: bool) -> list[config.Service]:
    """What a run starts: everything, less the video parts without a GPU. (The setup
    page isn't one of them; a hosted run never starts it.)"""
    return [s for s in config.SERVICES if gpu or not s.gpu]


def cmd_run(
    args: argparse.Namespace, *, argv: list[str] | None = None, setup_if_needed: bool = False
) -> int:
    public = getattr(args, "hosted", False)
    if getattr(args, "access", False) and not public:
        ui.error("--access goes with --hosted.")
        return 2
    if public:
        if not config.client_prebuilt():
            ui.error("Hosted mode serves the built chat page, never the development server. "
                     "Build it first: cd client && npm ci && npm run build")
            return 1
        # Every part this run starts reads these (procs.child_environment copies them).
        os.environ["HIBIKI_HOSTED"] = "1"
        if args.access:
            os.environ["HIBIKI_HOSTED_ACCESS"] = "1"
    gpu_available = _gpu_from_args(args)
    gpu = gpu_available and procs.has_generation_for_persona()
    # Ports another program holds move for this run; an older Hibiki's stay, so
    # the port checks below say to stop it.
    held = {s.port for s in config.SERVICES if s.name in {name for name, _ in procs.leftovers(config.SERVICES)}}
    config.use_ports(config.choose_ports(keep=held))

    report = None if args.skip_checks else checks.run(gpu=gpu)
    if report is not None and not report.ok:
        if setup_if_needed and not public and any(check.group != "ports" for check, _, _ in report.failures):
            ui.info("Opening guided setup to get Hibiki ready.")
            return cmd_app(args)
        checks.print_report(report, verbose=args.verbose)
        ui.error("Not starting. Fix the items above, then run 'python hibiki.py run' again.")
        return 1
    if argv is not None and (code := tui.bootstrap(argv, plain=args.plain)) is not None:
        return code
    if report is not None:
        checks.print_report(report, verbose=args.verbose)
    if not gpu and not public:
        message = "Generation is off, so new answers will be text only."
        if gpu_available and args.dashboard:
            message += " Open Settings in the browser monitor to turn on Talking video."
        ui.warn(message)

    services = run_services(gpu)
    interactive = tui.available(getattr(args, "plain", False))
    supervisor = procs.Supervisor(services, echo=not interactive)
    server = None

    ui.heading("Starting")
    try:
        if public:
            procs.mark_hosted_run(config.CHAT_URL, [s.name for s in services])
        supervisor.start_all()
        if not interactive:
            supervisor.wait_until_ready()

        if args.dashboard:
            server = dashboard.serve(supervisor, gpu=gpu_available)
            if server:
                try:
                    webbrowser.open(f"http://{dashboard.HOST}:{server.server_port}")
                except (OSError, webbrowser.Error) as error:
                    ui.warn(f"Couldn't open the browser: {error}. Open the monitor address below.")

        print()
        if public:
            limits = hosted.Limits.from_environment()
            ui.info(f"Hosted chat page: {config.CHAT_URL}  (point the Cloudflare tunnel here)")
            ui.info(f"Limits:  {limits.per_hour} questions per visitor an hour, {limits.per_day} new answers "
                    f"a day, {limits.max_chars} characters a question, {limits.at_once} at once")
            ui.info("Visitors: " + ("their Cloudflare Access sign-in email" if args.access
                                    else "a scrambled network address each"))
            ui.info("Usage:   logs/hosted.jsonl")
            queue = os.environ.get("HIBIKI_HOSTED_VIDEO_QUEUE") or 3
            ui.info(f"Video:   each new answer checked before recording, at most {queue} waiting" if gpu
                    else "Video:   off (needs a compatible GPU and a persona set up for video)")
            ui.info("The setup page is off. Give this run an OpenAI key with a monthly budget.")
        else:
            ui.info(f"Client:  {config.CHAT_URL}")
            ui.info(f"Service: http://127.0.0.1:{config.SERVICE_PORT}/docs  (Swagger UI)")
        if server:
            ui.info(f"Monitor: http://{dashboard.HOST}:{dashboard.PORT}")
        ui.info("Logs:    logs/")
        ui.info("Press Ctrl+C to stop.")
        print()
        # With the dashboard up, one crash shouldn't take everything down -
        # you want to read the log and restart that service.
        # Hosted, a part that stops is started again: the public is using it.
        if interactive:
            return tui.run(supervisor, keep_alive=bool(server), restart=public)
        return supervisor.supervise(keep_alive=bool(server), restart=public)
    finally:
        if server:
            server.shutdown()
        supervisor.stop_all()
        if public:
            procs.clear_hosted_run()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hibiki",
        description="Set up and run the whole Hibiki-AI system.",
        epilog="Run without a command to start Hibiki and open guided setup if needed.",
    )

    # The same flags are accepted before or after the subcommand, because
    # nobody should have to remember which side they go on. SUPPRESS keeps an
    # unused subcommand copy from overwriting the top-level one.
    common = argparse.ArgumentParser(add_help=False)
    for target, default in ((parser, False), (common, argparse.SUPPRESS)):
        target.add_argument(
            "--no-gpu",
            action="store_true",
            default=default,
            help="pretend there's no GPU: skip Generation and its models",
        )
        target.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            default=default,
            help="show passing and skipped checks too",
        )
        target.add_argument(
            "--plain",
            action="store_true",
            default=default,
            help="plain text output without the terminal dashboard or rich formatting",
        )

    sub = parser.add_subparsers(dest="command")

    new = sub.add_parser("new-persona", parents=[common], help="create a persona from transcripts in a guided page")
    new.set_defaults(func=cmd_new_persona)

    go = sub.add_parser(
        "go",
        parents=[common],
        help="open the guided setup and browser runner",
    )
    go.add_argument(
        "--skip-models", action="store_true", help="use text mode (video is optional in the setup page)"
    )
    go.add_argument(
        "--dashboard",
        action="store_true",
        help="compatibility flag; the setup page already monitors services",
    )
    go.set_defaults(func=cmd_go)

    check = sub.add_parser(
        "check", parents=[common], help="see what's missing, and how to fix each thing"
    )
    check.set_defaults(func=cmd_check)

    setup = sub.add_parser(
        "setup", parents=[common], help="install dependencies and download models"
    )
    setup.add_argument(
        "--skip-models", action="store_true", help="don't download the ~26 GB of weights"
    )
    setup.set_defaults(func=cmd_setup)

    models = sub.add_parser("models", parents=[common], help="download just the model weights")
    models.set_defaults(func=cmd_models)

    preview = sub.add_parser("video-preview", help="render a short low-VRAM lip-sync test")
    preview.add_argument("--device", choices=("directml", "cpu"), help="use DirectML on Windows or test on the CPU")
    preview.add_argument("--adapter", type=int, help="DirectML adapter index (default 0)")
    preview.add_argument("--seconds", type=float, help="preview length (default 3 seconds)")
    preview.add_argument("--output", help="a new .mp4 output path")
    preview.add_argument("--text", help="synthesize a short line with OmniVoice on the CPU")
    preview.add_argument("--language", choices=("en", "el", "zh"), help="language for --text (default en)")
    preview.set_defaults(func=cmd_video_preview)

    run = sub.add_parser("run", parents=[common], help="check, then start every service")
    run.add_argument("--skip-checks", action="store_true", help="start without checking first")
    run.add_argument(
        "--hosted",
        action="store_true",
        help="serve the chat page to the public through a tunnel: limits on, video and the setup page off",
    )
    run.add_argument(
        "--access",
        action="store_true",
        help="with --hosted: Cloudflare Access is in front and cloudflared checks its tokens, "
        "so each visitor is their sign-in email",
    )
    run.add_argument(
        "--dashboard",
        action="store_true",
        help=f"also serve a monitoring page on localhost:{dashboard.PORT}",
    )
    run.set_defaults(func=cmd_run)

    key = sub.add_parser(
        "key", parents=[common], help="open the setup page (API key and persona)"
    )
    key.set_defaults(func=cmd_key)

    # A name people will actually guess when they want the persona form.
    persona = sub.add_parser(
        "setup-persona",
        parents=[common],
        help="open the persona step in the guided setup",
    )
    persona.set_defaults(func=cmd_setup_persona)

    app_parser = sub.add_parser(
        "app", parents=[common], help="the setup and runner page (what Start Hibiki opens)"
    )
    app_parser.set_defaults(func=cmd_app)

    soft_reset = sub.add_parser(
        "soft-reset", parents=[common], help="remove the saved API keys and keep everything else"
    )
    soft_reset.set_defaults(func=cmd_soft_reset)

    pack = sub.add_parser(
        "pack", parents=[common], help="bundle gitignored files to carry to another machine"
    )
    pack.set_defaults(func=cmd_pack)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)

    # Keep the original arguments for the Textual bootstrap so its child can
    # still distinguish the default launch from an explicit run command.
    default_run = all(arg.startswith("-") and arg not in ("-h", "--help") for arg in argv)
    parse_argv = argv
    if default_run:
        parse_argv = ["run", *argv]
        if "--dashboard" not in argv and "--hosted" not in argv:
            parse_argv.append("--dashboard")

    args = parser.parse_args(parse_argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    # Subparsers don't inherit the top-level flags unless they're absent here.
    for flag in ("no_gpu", "verbose", "plain", "skip_models", "skip_checks", "dashboard"):
        if not hasattr(args, flag):
            setattr(args, flag, False)
    ui.set_plain(args.plain)
    try:
        if args.command == "run":
            return args.func(args, argv=argv, setup_if_needed=default_run)
        return args.func(args)
    except ui.Abort as exc:
        ui.error(str(exc))
        return 1
    except KeyboardInterrupt:
        print()
        return 130

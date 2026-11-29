"""Single entry point for the experiment tools."""
import sys


def main():
    """Dispatch ``python -m support <command> [options]`` to the matching module.

    Commands: train, runtime (one training job, used internally by train),
    evaluate, summarize and plot.

    Returns:
        Process exit code (0 on success).
    """
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print('Usage: python3 -m support {train,evaluate,plot,summarize} [options]')
        return 0
    command, args = sys.argv[1], sys.argv[2:]
    if command == 'train':
        from .training import main as run
    elif command == 'runtime':
        from .runtime import main as run
    elif command == 'evaluate':
        from .evaluation import main as run
    elif command == 'summarize':
        from .summarization import main as run
    elif command == 'plot':
        from .plotting import main as run
    else:
        raise ValueError('Unknown command: ' + command)
    return run(args) or 0


if __name__ == '__main__':
    # Expected user errors become a one-line message instead of a traceback.
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as error:
        print('ERROR:', error, file=sys.stderr)
        raise SystemExit(1)

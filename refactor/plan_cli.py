# The plan bin/bun-engine was cut with on 29 December 2026 (SOURCE was the one file it was then, with ABOUT, TOOL and the file list of
# version() already in it). Kept as an example of a plan; running it again needs that file.
SOURCE = 'bun-engine.one'
OUT = '../scripts/cli'
STDLIB = 'getpass glob hashlib json os re shlex shutil signal socket subprocess sys time urllib ports script_folders'.split()
LOCAL = ('ports', 'script_folders')
KEEP = 'main'
MODULES = [
    ('cli_base', '''What every part of bin/bun-engine uses: where things are, the table of servers, which of them run, and their addresses.

The parts, in the order in which they build on each other (each one only uses those above it):

  cli_base.py           this file
  cli_build.py          where llama.cpp and the boards' files are, running a program, building
  cli_run.py            the servers that run in this terminal: run, cluster, muse, embed, worker, fpga run
  cli_fetch.py          download, and the list of models of "get" and "status"
  cli_engines.py        the table of engines (ENGINES) and the commands made from it
  cli_table.py          the table of commands (@command), the parser, "help --json" for the web page
  cli_start.py          a server in the background, and the web page's own start
  cli_pool.py           the pool file, the pool server, what "status" shows
  cli_commands.py       start, stop, status, autostart, hardware, logs, web
  cli_pool_commands.py  pool, pool add | load | use | swap | remote | talk | ...
  cli_terminal.py       the commands that run in this terminal: rusting, llama, strata, fpga, muse, download, ...
  cli_short.py          get, bench, and what start, stop and logs understand in place of a server's name
  cli_help.py           the help texts
  cli_main.py           reads the words and runs the command

A new server is an entry in SERVERS here; a new command is a function with @command in cli_commands.py or cli_pool_commands.py, or a row in
cli_terminal.py. Parser, help text and web page follow from these tables.''', 'STATE'),
    ('cli_build', '''bin/bun-engine, what its commands do in this terminal: where llama.cpp and the boards' files are, running a program, and building.
State is in runs/bantam.

Each of these commands ends the tool: it replaces itself with the program it starts, or exits with that program's code.''', 'BANTAM'),
    ('cli_run', '''bin/bun-engine: the servers that run in this terminal: llama.cpp with a UD quant or AitherZeal ("run"), one model on several cards
("cluster"), Muse, embeddings, a worker for another PC, our own engine ("fpga run").''', 'run_ud'),
    ('cli_fetch', '''bin/bun-engine: fetching models with their checksums ("download"), and the models that "get" and "status" know.''', 'fetch'),
    ('cli_engines', '''bin/bun-engine: the table of engines (ENGINES), what each of them can do, and the commands made from it: ENGINE build | run | tune | check.''', 'update'),
    ('cli_table', '''bin/bun-engine: the table of commands, and what reads it: the parser, the usage line, "help --json" for the web page.''', 'COMMANDS'),
    ('cli_start', '''bin/bun-engine: starting a server in the background and waiting until it answers; the web page's own start.''', 'PICKED'),
    ('cli_pool', '''bin/bun-engine, the pool: runs/pools.json says which models there are, scripts/pool/pools.py runs them. Also what "status" shows of
servers, models and cards.''', 'binaries_module'),
    ('cli_commands', '''bin/bun-engine: the commands start, stop, status, autostart, hardware, logs and web, in the order of the help text and of the buttons.''', 'port_of'),
    ('cli_pool_commands', '''bin/bun-engine: the commands of the pool, in the order of the help text and of the buttons.''', 'pool_list'),
    ('cli_terminal', '''bin/bun-engine: the commands that run in this terminal, some of them for hours, so the web page has no buttons for them.''', 'terminal'),
    ('cli_short', '''bin/bun-engine: the short commands (docs/plan.md, section 2): status, get, start, stop, logs, bench (and "pool", in cli_pool_commands.py).
MODEL stands for the server or engine behind it; the longer words still work.''', 'ALIASES'),
    ('cli_help', '''bin/bun-engine: the help texts: the short list, "help --all", and more about single commands ("help COMMAND").''', None),
    ('cli_main', '''bin/bun-engine: reads the words and runs the command.''', 'old_start_files'),
]
MOVE = {
    # what several parts ask for comes first
    'engines': 'cli_base', 'qwen4_files': 'cli_base', 'binaries_module': 'cli_base', 'pools_module': 'cli_base', 'live_module': 'cli_base', 'service_module': 'cli_base',
    'engine_choice': 'cli_base', 'signal_group': 'cli_base', 'before_dashes': 'cli_base',
    'engine_built': 'cli_build', 'of_script': 'cli_build',
    'layers': 'cli_run', 'cpu_speed': 'cli_run', 'host_server': 'cli_run',
    'muse_file': 'cli_fetch', 'models': 'cli_fetch', 'installed': 'cli_fetch',
    'check_only': 'cli_engines', 'ENGINES': 'cli_engines', 'ENGINE_WORDS': 'cli_engines', 'GONE': 'cli_engines', 'words_of': 'cli_engines',
    'terminal': 'cli_table',
    'cards_now': 'cli_pool', 'engine_lines': 'cli_pool',
    'ABOUT': 'cli_help', 'NOTES': 'cli_help', 'MORE': 'cli_help', 'ENVIRONMENT': 'cli_help', 'SHORT': 'cli_help', 'help_text': 'cli_help', 'show_help': 'cli_help',
}
DROP = ['ROOT']
GIVEN = {'ROOT': 'cli_base'}
HEAD = {
    'cli_base': 'ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # this file is in scripts/cli/',
    'cli_main': '''# The order of these five is the order of the help text and of the web page's buttons: each adds its commands to the table when it is read.
import cli_commands  # noqa: F401
import cli_pool_commands  # noqa: F401
import cli_terminal  # noqa: F401
import cli_short  # noqa: F401
import cli_help  # noqa: F401''',
}
TAIL = {}

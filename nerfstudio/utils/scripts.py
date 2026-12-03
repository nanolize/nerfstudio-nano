import subprocess
import sys
from typing import Optional
from nerfstudio.utils.rich_utils import CONSOLE


def run_command(cmd: str, verbose=False) -> Optional[str]:
    result = subprocess.run(cmd,shell=True,check=False,capture_output=not verbose)
    if result.returncode:
        CONSOLE.rule('[bold red] :skull: :skull: :skull: ERROR :skull: :skull: :skull: ',style='red')
        CONSOLE.print(f'[bold red]Error running command: {cmd}')
        CONSOLE.rule(style='red')
        CONSOLE.print(result.stderr.decode('utf-8'))
        sys.exit(1)
    return result.stdout.decode('utf-8') if result.stdout is not None else result

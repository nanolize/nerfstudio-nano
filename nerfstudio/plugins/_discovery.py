import importlib
import os


def discover(points, group, environment, specification, console, method_names=False):
    configs, descriptions = {}, {}
    registered = points(group=group)
    for name in registered.names:
        item = registered[name].load()
        if isinstance(item, specification):
            key = item.config.method_name if method_names else name
            configs[key], descriptions[key] = item.config, item.description
        else:
            console.print(f'[bold yellow]Warning: Could not entry point {item} as it is not an instance of {specification.__name__}')
    if environment in os.environ:
        try:
            for definition in filter(None, os.environ[environment].split(',')):
                name, address = definition.split('=')
                console.print(f'[bold green]Info: Loading method {name} from environment variable')
                module, attribute = address.split(':')
                item = getattr(importlib.import_module(module), attribute)
                item = item() if callable(item) else item
                if not isinstance(item, specification):
                    raise TypeError('Method is not an instance of ' + specification.__name__)
                configs[name], descriptions[name] = item.config, item.description
        except Exception:
            console.print_exception()
            console.print('[bold red]Error: Could not load methods from environment variable ' + environment)
    return configs, descriptions

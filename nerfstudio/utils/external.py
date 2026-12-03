import sys


class _LazyError:
    def __init__(self, data):
        self.error = data

    class LazyErrorObj:
        def __init__(self, data):
            self.error = data

        def __call__(self, *args, **kwds):
            raise RuntimeError('Could not load package tinycudann.') from self.error

        def __getattr__(self, name):
            raise RuntimeError('Could not load package tinycudann') from self.error

    def __getattr__(self, name):
        return self.LazyErrorObj(self.error)


TCNN_EXISTS = False
tcnn_import_exception = None
try:
    import tinycudann as tcnn
    TCNN_EXISTS = True
except (ModuleNotFoundError, ImportError) as error:
    tcnn_import_exception = error
except EnvironmentError as error:
    if 'Unknown compute capability' not in error.args[0]:
        raise
    print('Could not load tinycudann: ' + str(error), file=sys.stderr)
    tcnn_import_exception = error
if tcnn_import_exception is not None:
    tcnn = _LazyError(tcnn_import_exception)

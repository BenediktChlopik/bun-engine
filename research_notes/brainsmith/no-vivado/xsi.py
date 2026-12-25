# stand-in for the Vivado simulator binding: lets FINN register its steps; nothing can be simulated with it
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return type(name, (), {})

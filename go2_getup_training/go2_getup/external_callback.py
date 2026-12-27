"""Registration hook for Isaac Lab's ``--external_callback`` option."""


def register() -> list[str]:
    """Import the task package (which registers its Gym tasks) and consume no arguments."""
    import go2_getup  # noqa: F401

    return []

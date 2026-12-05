"""
sources/ - one file per outside data provider.

Every source file follows the same recipe, so once you've read one you can
read them all:

    fetch(...)  -> asks the provider, and NEVER crashes: if the provider is
                   down, it returns a SourceResult with ok=False and a
                   short error message instead.
    parse(...)  -> turns the provider's raw reply into a list of Signals
                   (see models.py), applying the rules for that source.

Keeping fetch and parse apart means we can test the rules with saved sample
replies (tests/fixtures/) without touching the internet.
"""

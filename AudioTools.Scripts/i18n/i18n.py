"Stub for RVC i18n — always returns the input string."""


class I18nAuto:
    """Dummy i18n: passes text through untranslated."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __call__(self, text: str) -> str:
        return text

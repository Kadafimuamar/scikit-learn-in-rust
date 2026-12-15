# The PyO3 extension is not annotated; every native class and function is untyped.
from typing import Any

def __getattr__(name: str) -> Any: ...

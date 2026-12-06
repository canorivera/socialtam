"""User dataclass."""
from dataclasses import dataclass

@dataclass
class User:
    user_id: int
    name: str
    program: str
    semester: int
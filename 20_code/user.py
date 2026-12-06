from dataclasses import dataclass

@dataclass
class User:
    id: int
    name: str
    program: str
    semester: int
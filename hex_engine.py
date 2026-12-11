"""Board and rules for a local game of Hex."""

from dataclasses import dataclass
from enum import Enum


HEX_NEIGHBORS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))


class Colour(Enum):
    RED = 0
    BLUE = 1


@dataclass(frozen=True)
class Move:
    x: int
    y: int

    def is_swap(self):
        return (self.x, self.y) == (-1, -1)


class Board:
    def __init__(self, size = 11):
        if size < 1:
            raise ValueError("Board size must be positive")
        
        self.size = size
        self.cells: list[list[Colour | None]] = [[None] * size for _ in range(size)]
        self.turn = 1
        self.last_move: Move | None = None
        self.winner: Colour | None = None


    def to_move(self) -> Colour:
        return Colour((self.turn - 1) % 2)

    def play(self, move):
        if self.winner is not None:
            raise ValueError("The game has ended")
        
        if not isinstance(move, Move):
            raise ValueError(f"Expected a Move, got {move!r}")

        colour = self.to_move()
       
        if move.is_swap():
            if self.turn != 2:
                raise ValueError("A swap is only legal on turn two")
            opening = self.last_move
            assert opening is not None
            self.cells[opening.x][opening.y] = None
            self.cells[opening.y][opening.x] = colour
        else:
            x, y = move.x, move.y

            if not (0 <= x < self.size and 0 <= y < self.size):
                raise ValueError(f"Move is outside the board: {move}")
            
            if self.cells[x][y] is not None:
                raise ValueError(f"Cell is occupied: {move}")
            self.cells[x][y] = colour
            
            if self._has_connection(colour):
                self.winner = colour

        self.last_move = move
        self.turn += 1

    def _has_connection(self, colour):
        red = colour is Colour.RED
        edge = ((0, i) if red else (i, 0) for i in range(self.size))
        pending = [(x, y) for x, y in edge if self.cells[x][y] is colour]
        seen = set(pending)

        while pending:
            x, y = pending.pop()

            if (x if red else y) == self.size - 1:
                return True
            
            for dx, dy in HEX_NEIGHBORS:
                nx, ny = x + dx, y + dy
                neighbour = (nx, ny)
                if (0 <= nx < self.size and 0 <= ny < self.size
                        and neighbour not in seen and self.cells[nx][ny] is colour):
                    seen.add(neighbour)
                    pending.append(neighbour)

        return False

    def __str__(self):
        return "\n".join(
            " " * x + " ".join("." if cell is None else cell.name[0] for cell in row)
            for x, row in enumerate(self.cells)
        )

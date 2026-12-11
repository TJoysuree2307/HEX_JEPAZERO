import random

from agents.HexZero.HexZeroAgent import HexZeroAgent
from agents.HexZero.JEPAAgent import JEPAAgent
from hex_engine import Board, Colour


def main():
    seed = random.randrange(2**31)
    print(f"Seed: {seed}", flush=True)
    agents = {
        Colour.RED: HexZeroAgent(Colour.RED, seed=seed),
        Colour.BLUE: JEPAAgent(Colour.BLUE, seed=seed + 1),
    }


    board = Board()
    while board.winner is None:
        agent = agents[board.to_move()]
        board.play(agent.make_move(board.turn, board, board.last_move))

    print(board)
    print(f"Winner: {board.winner.name} ({type(agents[board.winner]).__name__})")


if __name__ == "__main__":
    main()

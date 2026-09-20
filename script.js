const WIN_LINES = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8],
  [0, 3, 6], [1, 4, 7], [2, 5, 8],
  [0, 4, 8], [2, 4, 6],
];

const boardEl = document.getElementById("board");
const statusEl = document.getElementById("status");
const resetBtn = document.getElementById("reset");

let cells = Array(9).fill(null);
let currentPlayer = "X";
let gameOver = false;

function checkResult(cells) {
  for (const line of WIN_LINES) {
    const [a, b, c] = line;
    if (cells[a] && cells[a] === cells[b] && cells[a] === cells[c]) {
      return { winner: cells[a], line };
    }
  }
  if (cells.every((cell) => cell !== null)) {
    return { winner: null, line: null, draw: true };
  }
  return null;
}

function render() {
  boardEl.querySelectorAll(".cell").forEach((button, index) => {
    button.textContent = cells[index] ?? "";
    button.disabled = cells[index] !== null || gameOver;
  });
}

function handleCellClick(index) {
  if (gameOver || cells[index] !== null) return;

  cells[index] = currentPlayer;
  const result = checkResult(cells);

  if (result?.winner) {
    gameOver = true;
    statusEl.textContent = `${result.winner} wins!`;
    result.line.forEach((i) => boardEl.children[i].classList.add("win"));
  } else if (result?.draw) {
    gameOver = true;
    statusEl.textContent = "It's a draw!";
  } else {
    currentPlayer = currentPlayer === "X" ? "O" : "X";
    statusEl.textContent = `${currentPlayer}'s turn`;
  }

  render();
}

function resetGame() {
  cells = Array(9).fill(null);
  currentPlayer = "X";
  gameOver = false;
  statusEl.textContent = `${currentPlayer}'s turn`;
  boardEl.querySelectorAll(".cell").forEach((button) => button.classList.remove("win"));
  render();
}

function buildBoard() {
  for (let i = 0; i < 9; i++) {
    const button = document.createElement("button");
    button.className = "cell";
    button.type = "button";
    button.setAttribute("role", "gridcell");
    button.setAttribute("aria-label", `Cell ${i + 1}`);
    button.addEventListener("click", () => handleCellClick(i));
    boardEl.appendChild(button);
  }
}

buildBoard();
resetBtn.addEventListener("click", resetGame);
resetGame();

import streamlit as st

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
]


def check_result(cells):
    for line in WIN_LINES:
        a, b, c = line
        if cells[a] and cells[a] == cells[b] == cells[c]:
            return cells[a], line
    if all(cells):
        return "draw", None
    return None, None


def reset_game():
    st.session_state.cells = [None] * 9
    st.session_state.current_player = "X"
    st.session_state.winner = None
    st.session_state.win_line = None


if "cells" not in st.session_state:
    reset_game()


def handle_click(index):
    if st.session_state.winner or st.session_state.cells[index]:
        return
    st.session_state.cells[index] = st.session_state.current_player
    winner, win_line = check_result(st.session_state.cells)
    if winner:
        st.session_state.winner = winner
        st.session_state.win_line = win_line
    else:
        st.session_state.current_player = "O" if st.session_state.current_player == "X" else "X"


st.title("Tic-Tac-Toe")

if st.session_state.winner == "draw":
    st.write("It's a draw!")
elif st.session_state.winner:
    st.write(f"{st.session_state.winner} wins!")
else:
    st.write(f"{st.session_state.current_player}'s turn")

game_over = st.session_state.winner is not None

for row in range(3):
    cols = st.columns(3)
    for col in range(3):
        index = row * 3 + col
        label = st.session_state.cells[index] or " "
        is_win_cell = st.session_state.win_line and index in st.session_state.win_line
        cols[col].button(
            label,
            key=f"cell_{index}",
            on_click=handle_click,
            args=(index,),
            disabled=bool(st.session_state.cells[index]) or game_over,
            type="primary" if is_win_cell else "secondary",
            use_container_width=True,
        )

st.button("New Game", on_click=reset_game)

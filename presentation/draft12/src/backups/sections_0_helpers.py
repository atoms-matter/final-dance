"""Small helpers shared by every sections_*.py file (exec'd first)."""


def x_sub(t, y=208):
    return e_txt(110, y, 1700, t, 26)


def x_head(x, y, w, t, size=25):
    return e_txt(x, y, w, t, size)


def x_foot_notes(b, foot, notes):
    b.append(e_foot(foot))
    return slide("".join(b), notes)

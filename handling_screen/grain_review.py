"""Paired actual rollouts. Use the same packing seed for the two contact variants."""

from granular import sim, material, D, Image, ImageDraw


def main():
    allrows = []
    for j in (4, 7):
        mat = material(j)
        probe, _ = sim(mat, 911, "rock", 24, rate=360)
        query, dose = sim(mat, 157, "flow", 28, rate=360, capture=True)
        allrows.append((probe, query, dose))
    frames = []
    for t in range(16):
        sheet = Image.new("RGB", (620, 490), "white")
        pen = ImageDraw.Draw(sheet)
        pen.text(
            (8, 7), "Same grain dimensions, different contact friction", fill="#152e3a"
        )
        for row, (probe, query, dose) in enumerate(allrows):
            y = 30 + row * 225
            pen.text(
                (10, y),
                ("Lower friction" if row == 0 else "Higher friction")
                + "  |  closed-gate probe",
                fill="black",
            )
            pen.text(
                (315, y),
                f"Independent discharge  |  final mass out {dose:.0%}",
                fill="black",
            )
            for x, f in [(12, probe[t]), (317, query[t])]:
                sheet.paste(Image.fromarray(f).resize((195, 195)), (x, y + 19))
        frames.append(sheet)
    frames[0].save(
        D / "grain-handling.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[90] * 15 + [750],
        loop=0,
    )


if __name__ == "__main__":
    main()

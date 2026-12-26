import numpy as np
import matplotlib.pyplot as plt
import cubic_spline_planner
import math

def load_path(file_path):
    xs = []
    ys = []
    with open(file_path, "r") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith('#'):  # Salta righe vuote o commenti
                continue
                
            parts = [p.strip() for p in line.split(',')]
            if len(parts) != 2:
                print(f"Riga {i} malformata: {repr(line)}")
                continue
                
            try:
                xs.append(float(parts[0]))
                ys.append(float(parts[1]))
            except ValueError as e:
                print(f"Riga {i} non numerica: {parts} -> {e}")
                continue
                
    print(f"Caricati {len(xs)} punti validi")
    return xs, ys
 

def main():
    xs, ys = load_path("oval_trj.txt")
    path_spline = cubic_spline_planner.Spline2D(xs, ys)

    s = np.arange(0, path_spline.s[-1], 0.1)

    rx, ry, ryaw, rk = [], [], [], []
    for i_s in s:
        ix, iy = path_spline.calc_position(i_s)
        rx.append(ix)
        ry.append(iy)
        ryaw.append(path_spline.calc_yaw(i_s))
        rk.append(path_spline.calc_curvature(i_s))

    flg, ax = plt.subplots(1)
    plt.plot(xs, ys, "xb", label="input")
    plt.plot(rx, ry, "-r", label="path_splineline")
    plt.grid(True)
    plt.axis("equal")
    plt.xlabel("x[m]")
    plt.ylabel("y[m]")
    plt.legend()

    flg, ax = plt.subplots(1)
    plt.plot(s, [math.degrees(iyaw) for iyaw in ryaw], "-r", label="yaw")
    plt.grid(True)
    plt.legend()
    plt.xlabel("line length[m]")
    plt.ylabel("yaw angle[deg]")

    flg, ax = plt.subplots(1)
    plt.plot(s, rk, "-r", label="curvature")
    plt.grid(True)
    plt.legend()
    plt.xlabel("line length[m]")
    plt.ylabel("curvature [1/m]")

    plt.show()


if __name__ == '__main__':
    main()   
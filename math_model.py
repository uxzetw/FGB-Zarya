"""Запускает весь расчёт по CSV: от измерений KSP до графиков."""
import argparse
import json
from pathlib import Path
import numpy as np
from flight_dynamics import ASCENT, load_flight, simulate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle
from matplotlib.ticker import MultipleLocator
from flight_dynamics import MU, R

# Столбцы массивов измерений, расчёта и разностей.
HEIGHT = 0
SPEED = 1
MASS = 2

STEPS = (1.0, 0.01, 0.0001)
COLORS = ("#163d63", "#a3442e", "#228078")
PHASES = {
    "ascent": "Взлёт",
    "circularization_coast": "Ожидание апоцентра",
    "circularization": "Подъём перицентра",
    "orbital_coast": "Свободный полёт",
    "correction_coast": "Ожидание перицентра",
    "correction": "Коррекция орбиты",
    "separation": "Отделение",
    "clearance": "Расхождение",
    "module_orientation": "Ориентация модуля",
    "module_burn": "Манёвр модуля",
}

MAIN_STEP = STEPS[1]
REFERENCE_STEP = STEPS[-1]

def main():
    parser = argparse.ArgumentParser(description="Сравнить траекторию KSP с методом Эйлера")
    parser.add_argument("telemetry", type=Path, nargs="?", default=Path(__file__).with_name("telemetry_continuous_20261214_181433_809445.csv"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().with_name("Графики и результаты"))
    cli = parser.parse_args()
    output = cli.output
    output.mkdir(parents=True, exist_ok=True)
    draw_coordinates(output / "coordinates.png")

    rows, times, phases, thrusts, measured, dropped_mass, initial = load_flight(cli.telemetry)
    initial = np.asarray(initial, dtype=float)
    check_telemetry(rows, times)
    takeoff_end = count_ascent_samples(phases)

    flight = (times, phases, thrusts, dropped_mass, initial)
    ascent = (times[:takeoff_end], phases[:takeoff_end], thrusts[:takeoff_end],
              dropped_mass[:takeoff_end], initial)
    measured_ascent = measured[:takeoff_end]

    earlier_parameters = np.loadtxt(Path(__file__).with_name("calibration_previous.txt"))
    earlier_ascent = simulate(*ascent, MAIN_STEP, *earlier_parameters)

    parameters = calibrate_ascent(ascent, measured_ascent, earlier_parameters)
    predicted = simulate(*flight, MAIN_STEP, *parameters)
    step_errors = compare_euler_steps(ascent, parameters)
    if not np.isfinite(predicted).all() or not all(np.isfinite(error).all() for _, error in step_errors):
        raise SystemExit("Интегратор не смог завершить расчёт.")

    draw_flight(times, measured, predicted, output / "flight.png")
    draw_flight(times[:takeoff_end], measured_ascent, predicted[:takeoff_end], output / "ascent.png", ascent=True)
    draw_convergence(times[:takeoff_end], step_errors, output / "steps.png")
    stats = summarize(rows, times, measured, predicted, takeoff_end, step_errors)
    stats["calibrated_parameters"] = parameters.tolist()
    stats["previous_ascent_rmse"] = np.sqrt(np.mean((earlier_ascent - measured_ascent) ** 2, axis=0)).tolist()
    save_results(output, stats, times, measured, predicted)

def count_ascent_samples(phases):
    count = int((phases == ASCENT).sum())
    if count < 2 or not (phases[:count] == ASCENT).all():
        raise SystemExit("Первые отсчёты должны составлять один участок взлёта.")
    return count

def compare_euler_steps(ascent, parameters):
    reference = simulate(*ascent, REFERENCE_STEP, *parameters)
    differences = []
    for step in STEPS[:2]:
        calculated = simulate(*ascent, step, *parameters)
        differences.append((step, calculated - reference))
    return differences

def save_results(output, stats, times, measured, predicted):
    (output / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: stats[key] for key in ("sample_count", "time_end", "gap_max", "delta_v")}))
    np.savetxt(
        output / "model.csv", np.column_stack((times, measured, predicted)), delimiter=",",
        header="time_s,ksp_altitude_m,ksp_speed_m_s,ksp_mass_kg,model_altitude_m,"
               "model_speed_m_s,model_mass_kg", comments="",
    )


def check_telemetry(rows, times):
    if len(rows) < 2 or rows[-1]["phase"] != "module_final":
        raise SystemExit("Журнал должен завершаться подтверждённым манёвром модуля.")
    if not (0 <= times[0] <= 0.5):
        raise SystemExit("Запись должна начинаться у отметки пуска.")
    max_gap = float(np.diff(times).max())
    if max_gap > 5:
        raise SystemExit(f"Обнаружен пропуск записи: {max_gap:.2f} с.")
    if float(rows[-1]["thrust_N"]) > 1 or float(rows[-1]["delta_v_m_s"]) < 5:
        raise SystemExit("Последний отсчёт не подтверждает завершение манёвра.")

def calibrate_ascent(ascent, measured, initial_parameters):
    times = ascent[0]
    window_start = np.searchsorted(times, times[-1] - 8)
    window_duration = float(times[-1] - times[window_start])
    sample_scale = np.sqrt(len(times))
    measured_height_and_speed = measured[:, :2]

    def residual(parameters):
        prediction = simulate(*ascent, 0.04, *parameters)
        error = prediction[:, :2] - measured_height_and_speed

        # Сравниваем весь взлёт, последние высоту и скорость и наклон высоты в конце.
        flight_error = (error / [1800, 40]).ravel() / sample_scale
        final_error = error[-1] / [180, 3]
        height_error_change = error[-1, 0] - error[window_start, 0]
        radial_speed_error = height_error_change / window_duration
        return np.concatenate((flight_error, final_error, [radial_speed_error / 3]))

    parameters = np.array(initial_parameters, dtype=float)
    parameter_adjustments = np.eye(3) * 0.05
    lower_limits = [1, -30, -70]
    upper_limits = [100, 30, 70]

    for _ in range(10):
        current_error = residual(parameters)
        current_error_size = np.linalg.norm(current_error)

        # Меняем каждый параметр по очереди и смотрим, как меняется ошибка.
        sensitivities = []
        for adjustment in parameter_adjustments:
            changed_error = residual(parameters + adjustment)
            sensitivities.append((changed_error - current_error) / 0.05)
        sensitivity_matrix = np.column_stack(sensitivities)

        # Метод наименьших квадратов подбирает поправку по этой матрице.
        correction = np.linalg.lstsq(sensitivity_matrix, -current_error, rcond=None)[0]
        if np.linalg.norm(correction) < 0.0001:
            break

        accepted = False
        for fraction in (1, 0.5, 0.25, 0.125, 0.0625):
            candidate = parameters + fraction * correction
            candidate = np.clip(candidate, lower_limits, upper_limits)
            candidate_error_size = np.linalg.norm(residual(candidate))
            if candidate_error_size < current_error_size:
                parameters = candidate
                accepted = True
                break
        if not accepted:
            break

    return parameters


def summarize(rows, times, measured, model, ascent_count, comparisons):
    residual = model - measured
    intervals = np.diff(times)
    max_gap_index = int(intervals.argmax())
    final = rows[-1]
    chunks = []
    for row in rows:
        phase = row["phase"]
        if phase not in PHASES:
            continue
        t = float(row["time_s"])
        if not chunks or chunks[-1]["phase"] != phase:
            chunks.append({"phase": phase, "label": PHASES[phase], "start": t, "end": t})
        else:
            chunks[-1]["end"] = t
    chunks = [item for item in chunks if item["phase"] != "module_orientation" or
              item["end"] > item["start"]]

    apoapsis, periapsis = (float(final[key]) for key in ("apoapsis_m", "periapsis_m"))
    semimajor_axis = R + (apoapsis + periapsis) / 2
    stage_runs = {}
    for row in rows:
        if row["phase"] == "ascent" and float(row["thrust_N"]) > 100:
            stage_runs.setdefault(row["stage"], []).append(float(row["time_s"]))

    stats = {
        "sample_count": len(rows),
        "time_start": float(times[0]),
        "time_end": float(times[-1]),
        "gap_max": float(intervals[max_gap_index]),
        "gap_start": float(times[max_gap_index]),
        "gap_end": float(times[max_gap_index + 1]),
        "gap_median": float(np.median(intervals)),
        "asc_end": float(times[ascent_count - 1]),
        "asc_n": ascent_count,
        "asc_rmse": np.sqrt(np.mean(residual[:ascent_count] ** 2, axis=0)).tolist(),
        "asc_mae": np.mean(np.abs(residual[:ascent_count]), axis=0).tolist(),
        "rmse": np.sqrt(np.mean(residual**2, axis=0)).tolist(),
        "post_ascent_rmse": np.sqrt(np.mean(residual[ascent_count:]**2, axis=0)).tolist(),
        "post_ascent_mae": np.mean(np.abs(residual[ascent_count:]), axis=0).tolist(),
        "mae": np.mean(np.abs(residual), axis=0).tolist(),
        "max_step_difference": [np.max(np.abs(diff), axis=0).tolist() for _, diff in comparisons],
        "apoapsis": apoapsis,
        "periapsis": periapsis,
        "period_min": float(2 * np.pi * np.sqrt(semimajor_axis**3 / MU) / 60),
        "eccentricity": float((apoapsis - periapsis) / (2 * semimajor_axis)),
        "final_mass": float(final["mass_kg"]),
        "final_speed": float(final["orbital_speed_m_s"]),
        "final_height": float(final["altitude_m"]),
        "delta_v": float(final["delta_v_m_s"]),
        "phase_intervals": chunks,
        "powered_ascent": {stage: [samples[0], samples[-1]] for stage, samples in stage_runs.items()},
    }
    return stats

def save_figure(fig, target):
    fig.savefig(target, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)

def draw_arrow(ax, start, end, color, label, label_position):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2, "mutation_scale": 15},
    )
    ax.text(*label_position, label, fontsize=11, color=color, va="center")

def draw_coordinates(target):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.2), layout="constrained")
    fig.patch.set_facecolor("white")

    left.set_title("Инерциальная система", fontsize=12, loc="left")
    left.add_patch(Circle((0, 0), 0.94, ec="#748da5", fc="#edf4f9", lw=1.1))
    point = np.array([1.13, 0.93])
    radius = point / np.linalg.norm(point)
    draw_arrow(left, (0, 0), (1.66, 0), "#657586", "x", (1.67, -0.02))
    draw_arrow(left, (0, 0), (0, 1.64), "#657586", "y", (0.03, 1.62))
    draw_arrow(left, (0, 0), point, COLORS[0], r"$\mathbf{r}$", (0.42, 0.60))
    draw_arrow(left, point, point - 0.63 * radius, COLORS[1],
                   r"$\mathbf{F}_{\mathrm{тяж}}$", (1.11, 0.69))
    left.scatter(*point, s=22, color=COLORS[0], zorder=5)
    left.scatter(0, 0, s=16, color=COLORS[0], zorder=5)
    left.text(-0.2, -0.24, "O", fontsize=10)
    left.text(-0.54, -0.52, "Кербин", fontsize=11, color=COLORS[0])
    left.text(1.13, 1.05, "Ракета", fontsize=10)
    left.set(xlim=(-1.05, 1.88), ylim=(-1.01, 1.78))

    right.set_title("Углы у ракеты", fontsize=12, loc="left")
    right.plot([-0.95, 1.25], [0, 0], ls="--", color="#8597a8", lw=1.0)
    right.plot([0, 0], [-0.62, 1.14], ls=":", color="#8597a8", lw=1.0)
    right.plot([0.09, 0.09, 0], [0, 0.09, 0.09], color="#8597a8", lw=1)
    draw_arrow(right, (0, 0), (0.75, 0.95), COLORS[1],
                   r"$\mathbf{F}_{\mathrm{тяги}}$", (0.79, 0.96))
    draw_arrow(right, (0, 0), (1.13, 0.38), COLORS[2],
                   r"$\mathbf{v}$", (1.17, 0.39))
    right.add_patch(Arc((0, 0), 0.95, 0.95, theta1=0, theta2=51.7,
                        ec=COLORS[1], lw=1.25))
    right.add_patch(Arc((0, 0), 1.45, 1.45, theta1=0, theta2=18.6,
                        ec=COLORS[2], lw=1.25))
    right.text(0.39, 0.24, r"$\alpha$", color=COLORS[1], fontsize=13)
    right.text(0.76, 0.09, r"$\beta$", color=COLORS[2], fontsize=13)
    right.scatter(0, 0, s=22, color=COLORS[0], zorder=5)
    right.text(-0.02, 1.22, "Радиальное направление", fontsize=9, ha="center")
    right.text(0.14, -0.21, "Местный горизонт", fontsize=9)
    right.set(xlim=(-1.02, 1.52), ylim=(-0.76, 1.46))

    for ax in (left, right):
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
    save_figure(fig, target)

def draw_flight(times, measured, predicted, target, *, ascent=False):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5), sharex=True, layout="constrained")

    # На взлёте удобны секунды, для всего полёта — минуты.
    if ascent:
        flight_time = times
        time_label = "Время от старта, с"
        tick_interval = 20
    else:
        flight_time = times / 60
        time_label = "Время от старта, мин"
        tick_interval = 5


    plot_flight_pair(axes[0], flight_time, measured[:, HEIGHT] / 1000,
                     predicted[:, HEIGHT] / 1000, "Высота, км")
    plot_flight_pair(axes[1], flight_time, measured[:, SPEED],
                     predicted[:, SPEED], "Орбит. скорость, м/с")
    plot_flight_pair(axes[2], flight_time, measured[:, MASS] / 1000,
                     predicted[:, MASS] / 1000, "Масса, т")

    axes[0].legend(loc="best", ncols=2, frameon=False)
    bottom_ax = axes[-1]
    bottom_ax.set_xlabel(time_label)
    bottom_ax.xaxis.set_major_locator(MultipleLocator(tick_interval))
    bottom_ax.set_xlim(0, flight_time[-1])
    save_figure(fig, target)


def plot_flight_pair(ax, times, ksp_values, model_values, label):
    ax.plot(times, ksp_values, color=COLORS[0], lw=1.7, label="KSP")
    ax.plot(times, model_values, color=COLORS[1], ls="--", lw=1.45, label="Расчёт")
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def draw_convergence(times, comparisons, target):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5), sharex=True, layout="constrained")
    plot_step_errors(axes[0], times, comparisons, HEIGHT, "Отклонение\nвысоты, м")
    plot_step_errors(axes[1], times, comparisons, SPEED, "Отклонение\nскорости, м/с")
    plot_step_errors(axes[2], times, comparisons, MASS, "Отклонение\nмассы, кг")

    axes[0].legend(title="Макс. шаг Эйлера", loc="upper left", ncols=2, frameon=False)
    bottom_ax = axes[-1]
    bottom_ax.xaxis.set_major_locator(MultipleLocator(20))
    bottom_ax.set_xlabel("Время от старта, с")
    bottom_ax.set_xlim(0, times[-1])
    save_figure(fig, target)


def plot_step_errors(ax, times, comparisons, column, label):
    coarse_step, coarse_difference = comparisons[0]
    fine_step, fine_difference = comparisons[1]
    coarse_label = f"{coarse_step:g}".replace(".", ",") + " с"
    fine_label = f"{fine_step:g}".replace(".", ",") + " с"

    ax.plot(times, np.abs(coarse_difference[:, column]), label=coarse_label,
            color=COLORS[0], ls="-", lw=1.6)
    ax.plot(times, np.abs(fine_difference[:, column]), label=fine_label,
            color=COLORS[1], ls="--", lw=1.6)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(label, fontsize=9)
    ax.grid(axis="y", which="major", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


if __name__ == "__main__":
    main()
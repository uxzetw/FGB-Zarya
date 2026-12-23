"""Чтение журнала KSP и один общий расчёт для модели и графиков."""

import csv
import math
from pathlib import Path
import numpy as np

R = 600000.0
MU = 3.5316e12
G0 = 9.80665
OMEGA = 2 * math.pi / 21549.425
ISP_SCALE_HEIGHT = 6148.4933191978225  # fit on early powered first-stage intervals
MONOPROP_KG_PER_UNIT = 4.0  # estimated from zero-main-thrust intervals, rounded

MEASURED_FIELDS = ("altitude_m", "orbital_speed_m_s", "mass_kg")
ASCENT, CIRCULARIZATION, CORRECTION, MODULE_BURN = 1, 2, 3, 4
PHASE_CODES = {
    "ascent": ASCENT,
    "circularization": CIRCULARIZATION,
    "correction": CORRECTION,
    "module_burn": MODULE_BURN,
}

def load_flight(log_path: Path):
    with log_path.open(newline="", encoding="utf-8") as file:
        by_time = {float(row["time_s"]): row for row in csv.DictReader(file)}

    times = np.array(sorted(by_time))
    if len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("Для модели нужны минимум два корректных временных отсчёта")
    rows = [by_time[time] for time in times]
    phases = np.array([PHASE_CODES.get(row["phase"], 0) for row in rows])
    thrusts = np.array([float(row["thrust_N"]) for row in rows])
    measured = np.array([
        [float(row[field]) for field in MEASURED_FIELDS]
        for row in rows
    ])

    # First recorded interval contains the launch command. Reconstruct the
    # one-sided effective thrust at its start from the local mass balance.
    if (thrusts[0] == 0 and thrusts[1] > 0 and
            rows[0]["part_count"] == rows[1]["part_count"]):
        hmid = (measured[0, 0] + measured[1, 0]) / 2
        isp_mid = 330 - 50 * math.exp(-max(0, hmid) / ISP_SCALE_HEIGHT)
        mean_thrust = (measured[0, 2] - measured[1, 2]) * isp_mid * G0 / (times[1] - times[0])
        thrusts[0] = min(thrusts[1], max(0, 2 * mean_thrust - thrusts[1]))
    # Auxiliary mass losses: separation OR measured monopropellant use.
    dropped_mass = np.zeros(len(rows))
    for index in range(1, len(rows)):
        # Смена номера ступени сама по себе не означает отделение.
        if int(rows[index]["part_count"]) < int(rows[index - 1]["part_count"]):
            elapsed = times[index] - times[index - 1]
            average_thrust = (thrusts[index - 1] + thrusts[index]) / 2
            burned_mass = average_thrust / (330 * G0) * elapsed
            mass_loss = measured[index - 1, 2] - measured[index, 2]
            dropped_mass[index] = max(0, mass_loss - burned_mass)
        else:
            # Do not double count propellant tanks lost at separation.
            used = float(rows[index - 1]["monopropellant"]) - float(rows[index]["monopropellant"])
            dropped_mass[index] = MONOPROP_KG_PER_UNIT * max(0, used)

    radial_speed = (measured[1, 0] - measured[0, 0]) / (times[1] - times[0])
    orbital_speed = measured[0, 1]
    tangential_speed = math.sqrt(max(0, orbital_speed**2 - radial_speed**2))
    initial = [R + measured[0, 0], 0, radial_speed, tangential_speed, measured[0, 2]]
    return rows, times, phases, thrusts, measured, dropped_mass, initial


def direction_of_thrust(phase, x, y, vx, vy, radius, altitude, speed, thrust, pitch_offset, pitch_slope):
    if phase == ASCENT:
        turn_fraction = max(0, min(1, 1 - (altitude - 1000) / 69000))
        base_pitch = math.pi / 2 * turn_fraction
        altitude_fraction = min(1, max(0, altitude / 70000))
        ramp = min(1, max(0, altitude / 1000))
        pitch_correction = (pitch_offset + pitch_slope * altitude_fraction) * ramp
        pitch = base_pitch + math.radians(pitch_correction)
        radial_x, radial_y = x / radius, y / radius
        radial_part, tangent_part = math.sin(pitch), math.cos(pitch)
        direction_x = radial_x * radial_part - radial_y * tangent_part
        direction_y = radial_y * radial_part + radial_x * tangent_part
        return direction_x, direction_y
    if speed > 0:
        direction = -1 if phase == CORRECTION else 1
        return direction * vx / speed, direction * vy / speed
    if thrust == 0:
        return 0, 0
    raise ValueError("Нельзя направить тягу по нулевой скорости")

def acceleration_and_impulse(
    x, y, vx, vy, mass, phase, radius, altitude, speed, thrust,
    drag_area, pitch_offset, pitch_slope,
):
    atmosphere_vx = -OMEGA * y
    atmosphere_vy = OMEGA * x
    air_vx = vx - atmosphere_vx
    air_vy = vy - atmosphere_vy
    air_speed = math.hypot(air_vx, air_vy)
    if altitude < 70000:
        density_ratio = math.exp(-max(0, altitude) / 5000)
    else:
        density_ratio = 0.0
    drag_per_speed = 0.5 * 1.223 * density_ratio * drag_area * air_speed

    isp = 330 - 50 * math.exp(-max(0, altitude) / ISP_SCALE_HEIGHT) if altitude < 70000 else 330.0
    thrust_direction_x, thrust_direction_y = direction_of_thrust(
        phase, x, y, vx, vy, radius, altitude, speed, thrust,
        pitch_offset, pitch_slope,
    )

    if phase == MODULE_BURN:
        isp = 290
    gravity_factor = MU / radius**3
    thrust_x = thrust * thrust_direction_x
    thrust_y = thrust * thrust_direction_y
    drag_x = drag_per_speed * air_vx
    drag_y = drag_per_speed * air_vy
    gravity_ax = -gravity_factor * x
    gravity_ay = -gravity_factor * y
    ax = (thrust_x - drag_x) / mass + gravity_ax
    ay = (thrust_y - drag_y) / mass + gravity_ay
    return ax, ay, isp

def euler_step(x, y, vx, vy, mass, ax, ay, thrust, isp, dt):
    x += vx * dt
    y += vy * dt
    vx += ax * dt
    vy += ay * dt
    mass -= thrust / (isp * G0) * dt
    return x, y, vx, vy, mass

def simulate(times, phases, thrusts, dropped_mass, initial, max_step, drag_area, pitch_offset, pitch_slope, return_states=False):
    x, y, vx, vy, mass = float(initial[0]), float(initial[1]), float(initial[2]), float(initial[3]), float(initial[4])
    result = np.empty((len(times), 5 if return_states else 3))
    if return_states:
        result[0,0], result[0,1], result[0,2], result[0,3], result[0,4] = x,y,vx,vy,mass
    else:
        result[0,0], result[0,1], result[0,2] = math.hypot(x, y) - R, math.hypot(vx, vy), mass

    for index in range(len(times) - 1):
        elapsed = float(times[index + 1] - times[index])
        substep_count = max(1, math.ceil(elapsed / max_step))
        dt = elapsed / substep_count
        phase = phases[index]
        first_thrust = float(thrusts[index])
        thrust_change = float(thrusts[index + 1]) - first_thrust

        for substep in range(substep_count):
            radius = math.hypot(x, y)
            altitude = radius - R
            speed = math.hypot(vx, vy)
            if radius < R - 100 or mass <= 0:
                result[index + 1:] = np.nan
                return result

            # Линейно меняем тягу между двумя соседними записями KSP.
            added_thrust = thrust_change * substep / substep_count
            thrust = first_thrust + added_thrust
            ax, ay, isp = acceleration_and_impulse(
                x, y, vx, vy, mass, phase, radius, altitude, speed, thrust,
                drag_area, pitch_offset, pitch_slope,
            )
            x, y, vx, vy, mass = euler_step(x, y, vx, vy, mass, ax, ay, thrust, isp, dt)

        # Массу отделения или расход монопропеллента вычитаем на границе интервала.
        mass -= float(dropped_mass[index + 1])
        if return_states:
            result[index+1,0],result[index+1,1],result[index+1,2],result[index+1,3],result[index+1,4] = x,y,vx,vy,mass
        else:
            result[index+1,0],result[index+1,1],result[index+1,2] = math.hypot(x, y) - R, math.hypot(vx, vy), mass
    return result
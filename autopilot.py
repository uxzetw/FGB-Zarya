import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

TARGET_ALTITUDE = 250_000
ATMOSPHERE_TOP = 70_000
MIN_DEBRIS_DISTANCE = 100

SAMPLE_INTERVAL = 0.20
COAST_SAMPLE_INTERVAL = 0.09
MAX_COAST_WARP = 1

MODULE_DELTA_V = 5
FORWARD, BACKWARD = 1, -1

CSV_COLUMNS = (
    "time_s",
    "phase",
    "altitude_m",
    "orbital_speed_m_s",
    "mass_kg",
    "thrust_N",
    "throttle",
    "apoapsis_m",
    "periapsis_m",
    "stage",
    "electric_charge",
    "monopropellant",
    "orientation_error_deg",
    "debris_distance_m",
    "delta_v_m_s",
    "part_count",
)


class Autopilot:
    def __init__(self, space_center, telemetry_file):
        self.space_center = space_center
        self.vessel = space_center.active_vessel
        self.telemetry_file = telemetry_file
        self.writer = csv.writer(telemetry_file)
        self.writer.writerow(CSV_COLUMNS)
        self.start_time = space_center.ut
        self.engines = {}
        self.phase = "prelaunch"
        self.last_sample_time = None
        self.last_progress_at = time.monotonic()

    def prepare(self):
        vessel = self.vessel
        if (
            vessel.control.current_stage != 8
            or vessel.resources.amount("ElectricCharge") < 900
        ):
            raise RuntimeError("Нужна заправленная ракета на стартовой площадке")
        self.engines = {
            engine.part.stage: engine
            for engine in vessel.parts.engines
            if engine.part.stage in (7, 5, 2)
        }
        if set(self.engines) != {7, 5, 2}:
            raise RuntimeError("Не найдены двигатели ступеней")

    def record(self, phase, angle=None, distance=None, delta_v=None):
        self.phase = phase
        vessel = self.vessel
        orbit = vessel.orbit
        current_time = self.space_center.ut - self.start_time
        if self.last_sample_time is None or current_time > self.last_sample_time:
            self.last_progress_at = time.monotonic()
        elif time.monotonic() - self.last_progress_at > 30:
            raise RuntimeError("Время KSP не менялось 30 секунд")
        self.last_sample_time = current_time
        self.writer.writerow(
            [
                current_time,
                phase,
                vessel.flight().mean_altitude,
                orbit.speed,
                vessel.mass,
                vessel.thrust,
                vessel.control.throttle,
                orbit.apoapsis_altitude,
                orbit.periapsis_altitude,
                vessel.control.current_stage,
                vessel.resources.amount("ElectricCharge"),
                vessel.resources.amount("MonoPropellant"),
                angle,
                distance,
                delta_v,
                len(vessel.parts.all),
            ]
        )
        self.telemetry_file.flush()

    def wait_and_record(self, duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            time.sleep(min(SAMPLE_INTERVAL, max(0, end - time.monotonic())))
            self.record(self.phase)

    def check_flight(self, *, allow_rails_warp=False):
        if self.vessel.resources.amount("ElectricCharge") < 30:
            raise RuntimeError("Недостаточный заряд")
        rails_warp = self.space_center.rails_warp_factor
        if self.space_center.physics_warp_factor or (rails_warp and not allow_rails_warp):
            raise RuntimeError("Неожиданное ускорение времени")

    def stop_thrust(self, disable_engines=False, *, logging=True):
        vessel = self.vessel
        vessel.control.throttle = 0
        if disable_engines:
            for engine in vessel.parts.engines:
                if engine.active:
                    engine.active = False
        for _ in range(5):
            vessel.control.throttle = 0
            if logging:
                self.wait_and_record(SAMPLE_INTERVAL)
            else:
                time.sleep(SAMPLE_INTERVAL)
        if vessel.thrust > 1:
            raise RuntimeError("Тяга не отключилась")

    def fire_next_stage(self):
        self.vessel.control.activate_next_stage()
        self.wait_and_record(0.5)
        print("Номер активной ступени:", self.vessel.control.current_stage)

    def check_stages(self):
        stage = self.vessel.control.current_stage
        altitude = self.vessel.flight().mean_altitude

        if stage == 7 and not self.engines[7].has_fuel:
            self.stop_thrust()
            self.fire_next_stage()
            self.fire_next_stage()
        elif stage == 5 and altitude >= ATMOSPHERE_TOP:
            self.fire_next_stage()
        elif stage in (4, 5) and not self.engines[5].has_fuel:
            self.stop_thrust()
            if stage == 5:
                if altitude < ATMOSPHERE_TOP:
                    raise RuntimeError("Раннее исчерпание второй ступени")
                self.fire_next_stage()
            self.fire_next_stage()
            self.fire_next_stage()
        elif stage == 2 and not self.engines[2].has_fuel:
            raise RuntimeError("Третья ступень исчерпана")

    def take_off(self):
        vessel = self.vessel
        control = vessel.control
        control.throttle = 0
        control.sas = False
        control.rcs = False
        steering = vessel.auto_pilot
        steering.reference_frame = vessel.surface_reference_frame
        steering.engaged = True
        steering.target_pitch_and_heading(90, 90)
        for seconds in range(5, 0, -1):
            print(seconds)
            time.sleep(1)

        self.start_time = self.space_center.ut
        self.record("ascent")
        control.throttle = 1
        self.fire_next_stage()
        panels_open = False
        while vessel.orbit.apoapsis_altitude < TARGET_ALTITUDE:
            self.check_flight()
            self.check_stages()
            altitude = vessel.flight().mean_altitude

            pitch = max(0, min(90, 90 * (1 - (altitude - 1_000) / 69_000)))
            steering.target_pitch_and_heading(pitch, 90)
            if (
                altitude >= ATMOSPHERE_TOP
                and control.current_stage <= 4
                and not panels_open
            ):
                control.solar_panels = True
                panels_open = True
            apoapsis = vessel.orbit.apoapsis_altitude
            control.throttle = min(1, max(0.05, (TARGET_ALTITUDE - apoapsis) / 10_000))
            self.record("ascent", abs(steering.error))
            print(f"Высота {altitude / 1_000:.2f} км, апоцентр {apoapsis / 1_000:.2f} км")
            if altitude > 1_000 and vessel.flight().vertical_speed < -10:
                raise RuntimeError("Ракета падает")
            time.sleep(0.2)

        self.stop_thrust()
        self.check_stages()

    def point_along_velocity(self, direction):
        vessel = self.vessel
        vessel.auto_pilot.engaged = False
        vessel.control.reaction_wheels = True
        vessel.control.rcs = True
        vessel.control.sas = True
        self.wait_and_record(0.5)
        modes = self.space_center.SASMode
        vessel.control.sas_mode = (
            modes.prograde if direction == FORWARD else modes.retrograde
        )

    def pointing_error(self, direction):
        vessel = self.vessel
        frame = vessel.orbit.body.non_rotating_reference_frame
        nose = vessel.direction(frame)
        velocity = vessel.velocity(frame)
        denominator = math.hypot(*nose) * math.hypot(*velocity)
        if denominator == 0:
            raise RuntimeError("Нельзя вычислить направление на нулевой скорости")
        cosine = direction * sum(a * b for a, b in zip(nose, velocity)) / denominator
        return math.degrees(math.acos(max(-1, min(1, cosine))))

    def estimate_burn_time(self, direction):
        vessel = self.vessel
        orbit = vessel.orbit
        radius = orbit.apoapsis if direction == FORWARD else orbit.periapsis
        mu = orbit.body.gravitational_parameter
        speed = math.sqrt(mu * (2 / radius - 1 / orbit.semi_major_axis))
        delta_v = abs(math.sqrt(mu / radius) - speed)
        exhaust_speed = vessel.specific_impulse * 9.80665
        thrust = vessel.available_thrust
        if exhaust_speed <= 0 or thrust <= 0:
            raise RuntimeError("Нет доступной тяги")
        fuel = vessel.mass * (1 - math.exp(-delta_v / exhaust_speed))
        return fuel / (thrust / exhaust_speed)

    def wait_for_burn_point(self, direction, duration, phase):
        orbit = self.vessel.orbit

        def time_left():
            return (
                orbit.time_to_apoapsis if direction == FORWARD else orbit.time_to_periapsis
            )

        self.record(phase)
        self.point_along_velocity(direction)
        previous = time_left()
        while previous > duration / 2 + 5:
            self.check_flight()
            angle = self.pointing_error(direction)
            self.record(phase, angle)
            print(f"До манёвра {previous:.1f} с, ошибка {angle:.2f}°")
            time.sleep(0.3)
            current = time_left()
            if current > previous + 10:
                raise RuntimeError("Пропущена точка манёвра")
            previous = current
        if self.pointing_error(direction) > 5:
            raise RuntimeError("Ориентация не достигнута")

    def record_orbital_wait(self, target_time):
        space_center = self.space_center
        self.record("orbital_coast")
        try:
            if target_time - space_center.ut > 60:
                space_center.rails_warp_factor = MAX_COAST_WARP
            while space_center.ut < target_time:
                self.check_flight(allow_rails_warp=True)
                if target_time - space_center.ut < 15:
                    space_center.rails_warp_factor = 0
                self.record("orbital_coast")
                time.sleep(COAST_SAMPLE_INTERVAL)
        finally:
            space_center.rails_warp_factor = 0
        self.record("orbital_coast")

    def change_orbit(self, direction, target_altitude):
        vessel = self.vessel
        phase = "circularization" if direction == FORWARD else "correction"
        tolerance = 5_000 if direction == FORWARD else 2_000
        duration = self.estimate_burn_time(direction)
        self.wait_for_burn_point(direction, duration, phase + "_coast")
        start = self.space_center.ut
        no_thrust_since = None

        while True:
            self.check_flight()
            orbit = vessel.orbit
            apoapsis = orbit.apoapsis_altitude
            periapsis = orbit.periapsis_altitude
            if direction == FORWARD:
                remaining = target_altitude - periapsis
            else:
                remaining = apoapsis - target_altitude
            angle = self.pointing_error(direction)
            self.record(phase, angle)
            print(
                f"Ап {apoapsis / 1_000:.2f} км, Пе {periapsis / 1_000:.2f} км, "
                f"тяга {vessel.thrust:.0f} Н"
            )
            if remaining <= tolerance:
                break
            if (
                angle > 1
                or self.space_center.ut - start > 180
                or vessel.flight().mean_altitude < 100_000
            ):
                raise RuntimeError("Небезопасный орбитальный разгон")
            if direction == BACKWARD and periapsis < target_altitude - 10_000:
                raise RuntimeError("Слишком низкий перицентр")

            self.check_stages()
            if remaining > 50_000:
                vessel.control.throttle = 1
            elif remaining > 15_000:
                vessel.control.throttle = 0.3
            elif remaining > 5_000:
                vessel.control.throttle = 0.05
            else:
                vessel.control.throttle = 0.02
            time.sleep(0.2)

            if vessel.thrust < 100:
                now = self.space_center.ut
                if no_thrust_since is None:
                    no_thrust_since = now
                if now - no_thrust_since > 3:
                    raise RuntimeError("Нет фактической тяги")
            else:
                no_thrust_since = None

        self.stop_thrust()
        vessel.control.rcs = False
        self.record(phase + "_end", self.pointing_error(direction))

    def separate_module(self):
        self.record("separation")
        self.stop_thrust(disable_engines=True)
        self.vessel.auto_pilot.engaged = False
        self.vessel.control.rcs = False
        self.vessel.control.sas = True
        self.vessel.control.sas_mode = self.space_center.SASMode.stability_assist
        if self.vessel.orbit.periapsis_altitude < 100_000:
            raise RuntimeError("Небезопасная орбита")

        debris = []
        separator_names = (
            "Разъединитель 2/3 ступени Протон",
            "Разъединитель грузового отсека Протон",
        )
        for name in separator_names:
            separator = next(
                (
                    part
                    for part in self.vessel.parts.decouplers
                    if part.part.title == name and not part.decoupled
                ),
                None,
            )
            if separator is None:
                if name == separator_names[0]:
                    continue
                raise RuntimeError("Нет разделителя полезной нагрузки")
            before = list(self.space_center.vessels)
            separator.decouple()
            self.vessel = self.space_center.active_vessel
            self.wait_and_record(2)
            self.stop_thrust(disable_engines=True)
            detached = [
                part
                for part in self.space_center.vessels
                if part not in before and part != self.vessel
            ]
            if not detached:
                raise RuntimeError("Не удалось идентифицировать отделившуюся ступень")
            debris.extend(detached)
            self.record("separation")

        engines = self.vessel.parts.engines
        if len(engines) != 2 or not all("24-77" in engine.part.title for engine in engines):
            raise RuntimeError("Активный аппарат не Заря")
        return debris

    def wait_for_clearance(self, debris):
        vessel = self.vessel
        frame = vessel.orbit.body.non_rotating_reference_frame
        start = self.space_center.ut
        clear_since = None
        while self.space_center.ut - start < 600:
            self.check_flight()
            origin = vessel.position(frame)
            velocity = vessel.velocity(frame)
            closest = math.inf
            all_moving_away = True
            for part in debris:
                offset = tuple(b - a for a, b in zip(origin, part.position(frame)))
                relative_velocity = tuple(
                    b - a for a, b in zip(velocity, part.velocity(frame))
                )
                distance = math.hypot(*offset)
                closest = min(closest, distance)

                if sum(a * b for a, b in zip(offset, relative_velocity)) <= 0:
                    all_moving_away = False

            self.record("clearance", distance=closest)
            print(f"До ближайшей отделившейся ступени: {closest:.1f} м")
            if closest >= MIN_DEBRIS_DISTANCE and all_moving_away:
                now = self.space_center.ut
                if clear_since is None:
                    clear_since = now
                if now - clear_since >= 5:
                    return
            else:
                clear_since = None
            time.sleep(0.5)
        raise RuntimeError("Безопасное расхождение не подтверждено")

    def burn_module_engines(self):
        vessel = self.vessel
        self.record("module_orientation")
        self.point_along_velocity(FORWARD)
        start = self.space_center.ut
        while True:
            self.check_flight()
            angle = self.pointing_error(FORWARD)
            if angle <= 2:
                break
            self.record("module_orientation", angle)
            if self.space_center.ut - start > 120:
                raise RuntimeError("Заря не развернулась")
            time.sleep(0.3)

        engines = vessel.parts.engines
        if not all(engine.has_fuel for engine in engines):
            raise RuntimeError("Нет топлива модуля")
        for engine in engines:
            engine.active = True

        delta_v = 0
        start = previous_time = self.space_center.ut
        while delta_v < MODULE_DELTA_V:
            self.check_flight()
            if self.pointing_error(FORWARD) > 5 or self.space_center.ut - start > 60:
                raise RuntimeError("Ошибка манёвра модуля")
            vessel.control.throttle = 0.3 if MODULE_DELTA_V - delta_v > 1 else 0.05
            time.sleep(0.1)
            now = self.space_center.ut

            delta_v += vessel.thrust / vessel.mass * (now - previous_time)
            previous_time = now
            self.record("module_burn", self.pointing_error(FORWARD), delta_v=delta_v)
            print(f"Накопленное Δv: {delta_v:.3f} м/с")
        self.stop_thrust(disable_engines=True)
        vessel.control.rcs = False
        self.record("module_final", self.pointing_error(FORWARD), delta_v=delta_v)

    def run(self):
        space_center = self.space_center
        space_center.rails_warp_factor = 0
        space_center.physics_warp_factor = 0
        self.take_off()

        orbit = self.vessel.orbit
        self.change_orbit(FORWARD, orbit.apoapsis_altitude)
        if orbit.apoapsis_altitude - orbit.periapsis_altitude > 5_000:
            time_to_periapsis = orbit.time_to_periapsis
            if time_to_periapsis > 180:
                self.vessel.control.sas = False
                self.vessel.control.rcs = False
                self.record_orbital_wait(space_center.ut + time_to_periapsis - 180)
            self.change_orbit(BACKWARD, orbit.periapsis_altitude)

        if (
            abs(orbit.apoapsis_altitude - TARGET_ALTITUDE) > 10_000
            or abs(orbit.periapsis_altitude - TARGET_ALTITUDE) > 10_000
        ):
            raise RuntimeError("Орбита вне допуска ±10 км; отделение запрещено")
        debris = self.separate_module()
        panels = self.vessel.parts.solar_panels
        if len(panels) != 2 or not all(panel.deployed for panel in panels):
            raise RuntimeError("Панели не готовы")
        self.wait_for_clearance(debris)
        self.burn_module_engines()
        if len(self.vessel.parts.solar_panels) != 2:
            raise RuntimeError("Потеря солнечной панели")
        orbit = self.vessel.orbit
        print("Миссия завершена")
        print(
            f"Апоцентр: {orbit.apoapsis_altitude:.0f} м, "
            f"перицентр: {orbit.periapsis_altitude:.0f} м"
        )
        print(f"Масса: {self.vessel.mass:.1f} кг")

    def finish(self):
        self.space_center.rails_warp_factor = 0
        self.stop_thrust(disable_engines=True, logging=False)
        self.vessel.auto_pilot.engaged = False
        self.vessel.control.rcs = False


def main():
    import krpc

    filename = Path(
        "telemetry_continuous_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv"
    )
    connection = krpc.connect(name="ФГБ Заря")
    try:
        with filename.open("x", newline="", encoding="utf-8") as file:
            autopilot = Autopilot(connection.space_center, file)
            autopilot.prepare()
            try:
                autopilot.run()
            except (Exception, KeyboardInterrupt):
                try:
                    autopilot.finish()
                except Exception as cleanup_error:
                    print(
                        f"Не удалось завершить аварийную остановку: {cleanup_error}",
                        file=sys.stderr,
                    )
                raise
            else:
                autopilot.finish()
    finally:
        connection.close()
        if filename.exists():
            print("Телеметрия:", filename)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Миссия остановлена: {error}") from error

import time
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

config = SOFollowerRobotConfig(
    port="COM4",
    id="so101_follower_main",
    use_degrees=True,
)

robot = SOFollower(config)
robot.connect(calibrate=False)

try:
    # 1. Проверяем напряжение на всех 6 сервах (120 = 12.0 В, 50 = 5.0 В)
    volts = robot.bus.sync_read("Present_Voltage")
    print("Напряжение на сервах (x0.1 В):", volts)

    # 2. Читаем текущие углы всех суставов
    obs = robot.get_observation()
    print("Текущие углы:", {k: round(v, 1) for k, v in obs.items()})

    # 3. Отправляем команду сдвинуть один сустав на +15 градусов
    joint = "shoulder_pan.pos"  # можно менять на wrist_flex.pos, wrist_roll.pos и т.д.
    start_pos = obs[joint]

    print(f"Двигаем {joint}: {start_pos:.1f} -> {start_pos + 15:.1f}")
    robot.send_action({joint: start_pos + 15.0})
    time.sleep(1.5)

    after = robot.get_observation()
    print(f"Фактический угол {joint} после команды:", round(after[joint], 1))

    # 4. Возвращаем сустав обратно
    robot.send_action({joint: start_pos})
    time.sleep(1.5)
finally:
    robot.disconnect()
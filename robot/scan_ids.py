from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

PORT = "COM6"
BAUDRATES = [1_000_000, 500_000, 250_000, 115_200, 57_600, 38_400, 19_200, 9_600]

for baud in BAUDRATES:
    r = SOFollower(SOFollowerRobotConfig(port=PORT, id="so101_follower_main"))
    r.bus.default_baudrate = baud
    try:
        r.bus.connect(handshake=False)
        found = {}
        for motor_id in range(1, 21):
            try:
                model = r.bus.ping(motor_id)
                if model is not None:
                    found[motor_id] = model
            except Exception:
                pass
        print(f"Baud {baud}: {found}")
    except Exception as e:
        print(f"Baud {baud}: ошибка подключения ({e})")
    finally:
        try:
            r.bus.disconnect()
        except Exception:
            pass
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

r = SOFollower(SOFollowerRobotConfig(port="COM3", id="so101_follower_main"))
r.connect(calibrate=False)

regs = [
    "Min_Voltage_Limit",
    "Max_Voltage_Limit",
    "Present_Voltage",
    "Torque_Enable",
    "Max_Torque_Limit",
    "Operating_Mode",
    "Status",
]

for k in regs:
    try:
        print(k, r.bus.sync_read(k))
    except Exception as e:
        print(k, "-> skip:", type(e).__name__)

r.disconnect()
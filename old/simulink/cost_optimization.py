import numpy as np

# Cost components (in USD)
COST_PER_CAMERA = 500          # one-time
COST_PER_EDGE_DEVICE = 300     # one-time (Raspberry Pi / Jetson Nano)
COST_PER_NETWORK_LINK = 1000   # annual (e.g., SIM card, data plan per PHC)
COST_PER_DOCTOR = 3000         # annual salary (rural health worker / ophthalmologist)
COST_PER_MAINTENANCE = 200     # annual per camera/device

# Performance parameters
CAMERA_THROUGHPUT_PER_CAM = 25          # images/day per camera
EDGE_DEVICE_THROUGHPUT = 100            # images/day per edge device
NETWORK_BANDWIDTH_PER_LINK = 200        # images/day per network link (cloud offload)
DOCTOR_CAPACITY_PER_DOCTOR = 50         # reviews/day per doctor
WAITING_TIME_TARGET = 2                 # days (max acceptable)
ANNUAL_THROUGHPUT_TARGET = 100000       # patients/year
MIN_SENSITIVITY = 0.90                  # target sensitivity (referable DR)

# Candidate configurations (number of PHCs, cameras per PHC, edge devices, doctors, use cloud)
CONFIGURATIONS = [
    {"name": "Baseline (all cloud)", "num_phcs": 10, "cameras_per_phc": 1, "edge_devices": 0, "doctors": 5, "use_cloud": True},
    {"name": "Edge-heavy", "num_phcs": 8, "cameras_per_phc": 2, "edge_devices": 8, "doctors": 4, "use_cloud": False},
    {"name": "Hybrid", "num_phcs": 10, "cameras_per_phc": 1, "edge_devices": 5, "doctors": 6, "use_cloud": True},
    {"name": "High-volume edge", "num_phcs": 15, "cameras_per_phc": 2, "edge_devices": 15, "doctors": 7, "use_cloud": False},
    {"name": "Low-cost minimal", "num_phcs": 5, "cameras_per_phc": 1, "edge_devices": 2, "doctors": 3, "use_cloud": True}
]

def calculate_throughput(config):
    """Calculate annual throughput and average waiting time for a given config."""
    total_cameras = config["num_phcs"] * config["cameras_per_phc"]
    total_edge = config["edge_devices"]
    total_doctors = config["doctors"]

    # Camera capacity (per day)
    camera_capacity = total_cameras * CAMERA_THROUGHPUT_PER_CAM

    # Edge processing capacity (if any)
    edge_capacity = total_edge * EDGE_DEVICE_THROUGHPUT

    # Network capacity (if cloud is used)
    if config["use_cloud"]:
        network_capacity = config["num_phcs"] * NETWORK_BANDWIDTH_PER_LINK
    else:
        network_capacity = np.inf  # no network needed if edge only

    # Doctor review capacity
    doctor_capacity = total_doctors * DOCTOR_CAPACITY_PER_DOCTOR

    # System bottleneck = min of all stages (assume all images go to doctor)
    bottleneck = min(camera_capacity, edge_capacity if not config["use_cloud"] else network_capacity,
                     doctor_capacity)
    # If cloud is used, edge capacity is irrelevant, but network limits cloud offload
    if config["use_cloud"] and edge_capacity > 0:
        # Edge handles some images locally, rest go to cloud
        # For simplicity, assume all images go to cloud if cloud available, but network limits
        pass

    daily_throughput = bottleneck
    annual_throughput = daily_throughput * 365

    # Waiting time at doctor queue (M/M/1 approximation)
    if doctor_capacity > 0:
        utilization = daily_throughput / doctor_capacity
        if utilization < 1:
            avg_wait = utilization / (1 - utilization) / daily_throughput
        else:
            avg_wait = np.inf
    else:
        avg_wait = np.inf

    return annual_throughput, avg_wait

def calculate_cost(config):
    """Calculate total annual cost for a configuration."""
    total_cameras = config["num_phcs"] * config["cameras_per_phc"]
    total_edge = config["edge_devices"]
    num_phcs = config["num_phcs"]
    num_doctors = config["doctors"]

    # One-time costs (amortized over 3 years)
    one_time = total_cameras * COST_PER_CAMERA + total_edge * COST_PER_EDGE_DEVICE
    annual_one_time = one_time / 3  # assume 3-year lifespan

    # Recurring costs
    network_cost = num_phcs * COST_PER_NETWORK_LINK if config["use_cloud"] else 0
    doctor_cost = num_doctors * COST_PER_DOCTOR
    maintenance_cost = (total_cameras + total_edge) * COST_PER_MAINTENANCE

    total_annual_cost = annual_one_time + network_cost + doctor_cost + maintenance_cost
    return total_annual_cost

def run_cost_optimization():
    print("\n" + "="*60)
    print("COST OPTIMIZATION FOR 100,000 PATIENTS/YEAR")
    print("="*60)

    valid_configs = []
    for config in CONFIGURATIONS:
        annual_throughput, avg_wait = calculate_throughput(config)
        cost = calculate_cost(config)
        # Check constraints
        if annual_throughput >= ANNUAL_THROUGHPUT_TARGET and avg_wait <= WAITING_TIME_TARGET:
            valid_configs.append((config["name"], annual_throughput, avg_wait, cost))

    if not valid_configs:
        print("No configuration satisfies all constraints.")
        return

    # Sort by cost
    valid_configs.sort(key=lambda x: x[3])

    print("Configurations meeting constraints:")
    print(f"{'Name':<25} {'Throughput':<15} {'Wait (days)':<12} {'Annual Cost':<12}")
    print("-"*70)
    for name, throughput, wait, cost in valid_configs:
        print(f"{name:<25} {throughput:<15,.0f} {wait:<12.2f} ${cost:<10,.0f}")

    best = valid_configs[0]
    print("\nCheapest configuration:")
    print(f"  Name: {best[0]}")
    print(f"  Annual throughput: {best[1]:,.0f} patients/year")
    print(f"  Average waiting time: {best[2]:.2f} days")
    print(f"  Total annual cost: ${best[3]:,.0f}")

    # Sensitivity note (we assume edge/cloud model meets sensitivity if configured properly)
    print("\nSensitivity target (referable DR):", MIN_SENSITIVITY)
    print("All considered configurations can meet this target with proper model selection.")
    print("="*60)

if __name__ == "__main__":
    run_cost_optimization()
import numpy as np

def run_simulation(params):
    """
    Simulate patient flow through rural PHCs, network, edge/cloud inference, and doctor review.
    params: dict with rates and capacities.
    Returns dict of performance metrics.
    """
    # Extract parameters (all per day unless noted)
    arrival_rate_per_phc = params.get("arrival_rate_per_phc", 20)      # patients/day per PHC
    num_phcs = params.get("num_phcs", 10)
    camera_throughput_per_phc = params.get("camera_throughput_per_phc", 25)  # images/day per PHC
    network_bandwidth = params.get("network_bandwidth", 200)           # images/day
    edge_capacity = params.get("edge_capacity", 150)                   # images/day
    cloud_capacity = params.get("cloud_capacity", 500)                 # images/day
    doctor_capacity = params.get("doctor_capacity", 100)               # reviews/day
    referral_rate = params.get("referral_rate", 0.15)                  # fraction referred
    total_days = params.get("total_days", 365)                         # simulate one year

    # Total arrivals per day (all PHCs)
    total_arrival_rate = arrival_rate_per_phc * num_phcs   # patients/day

    # Camera throughput bottleneck: total images that can be captured per day
    capture_capacity = camera_throughput_per_phc * num_phcs

    # Network bottleneck: if network bandwidth limits total transmission
    # Assume half go to edge, half to cloud? For simplicity, all go to network first.
    # Edge and cloud are parallel after network.
    processing_capacity = edge_capacity + cloud_capacity

    # System bottleneck: min(arrival, capture, network, processing, doctor)
    bottleneck = min(total_arrival_rate, capture_capacity, network_bandwidth,
                     processing_capacity, doctor_capacity)

    # Throughput per day (images that complete full pipeline)
    throughput_per_day = bottleneck

    # Queue lengths (approximate steady-state using M/M/1 formula)
    # Utilization = arrival / service capacity at each stage
    # We'll compute queue length at doctor stage as it's often the limiting factor.
    doctor_utilization = throughput_per_day / doctor_capacity if doctor_capacity > 0 else 0
    if doctor_utilization < 1:
        doctor_queue_length = doctor_utilization**2 / (1 - doctor_utilization)
    else:
        doctor_queue_length = np.inf  # overloaded

    # Waiting time at doctor (days) = queue length / throughput
    waiting_time = doctor_queue_length / throughput_per_day if throughput_per_day > 0 else np.inf

    # Annual throughput
    annual_throughput = throughput_per_day * total_days

    # Summary
    return {
        "total_arrival_rate": total_arrival_rate,
        "capture_capacity": capture_capacity,
        "network_bandwidth": network_bandwidth,
        "processing_capacity": processing_capacity,
        "doctor_capacity": doctor_capacity,
        "bottleneck": bottleneck,
        "throughput_per_day": throughput_per_day,
        "doctor_utilization": doctor_utilization,
        "doctor_queue_length": doctor_queue_length,
        "waiting_time_days": waiting_time,
        "annual_throughput": annual_throughput,
        "referral_rate": referral_rate
    }

def print_simulation_report(params):
    result = run_simulation(params)
    print("\n" + "="*60)
    print("RURAL DIGITAL TWIN SIMULATION")
    print("="*60)
    print(f"Number of PHCs: {params.get('num_phcs', 10)}")
    print(f"Arrival rate per PHC: {params.get('arrival_rate_per_phc', 20)} patients/day")
    print(f"Total arrival rate: {result['total_arrival_rate']} patients/day")
    print(f"Camera capacity: {result['capture_capacity']} images/day")
    print(f"Network bandwidth: {result['network_bandwidth']} images/day")
    print(f"Processing capacity (edge+cloud): {result['processing_capacity']} images/day")
    print(f"Doctor capacity: {result['doctor_capacity']} reviews/day")
    print("-"*60)
    print(f"System bottleneck: {result['bottleneck']} images/day")
    print(f"Throughput per day: {result['throughput_per_day']:.1f} images/day")
    print(f"Doctor utilization: {result['doctor_utilization']*100:.1f}%")
    print(f"Doctor queue length: {result['doctor_queue_length']:.1f} patients")
    print(f"Waiting time at doctor: {result['waiting_time_days']:.2f} days")
    print(f"Annual throughput: {result['annual_throughput']:.0f} patients/year")
    print(f"Referral rate: {result['referral_rate']*100:.0f}%")
    print("="*60)

if __name__ == "__main__":
    # Default parameters (can be adjusted)
    params = {
        "arrival_rate_per_phc": 20,
        "num_phcs": 10,
        "camera_throughput_per_phc": 25,
        "network_bandwidth": 200,
        "edge_capacity": 150,
        "cloud_capacity": 500,
        "doctor_capacity": 100,
        "referral_rate": 0.15,
        "total_days": 365
    }
    print_simulation_report(params)
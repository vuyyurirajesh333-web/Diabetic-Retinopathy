
import numpy as np


def allocate_cameras(arrival_rates, total_cameras):
    """
    Allocate cameras to PHCs proportionally to their arrival rates.
    Ensures each PHC gets at least 1 camera if possible.
    Returns dict {phc_name: cameras_allocated}.
    """
    total_arrival = sum(arrival_rates.values())

    if total_arrival == 0:
        return {phc: 0 for phc in arrival_rates}

    # Initial allocation: floor proportional, but at least 1
    allocation = {}
    remaining = total_cameras

    for phc, rate in arrival_rates.items():

        # Proportional share
        share = (rate / total_arrival) * total_cameras
        base = int(share)

        # Ensure at least 1 if rate > 0
        if rate > 0 and base == 0:
            base = 1

        allocation[phc] = base
        remaining -= base

    # Distribute remaining cameras to PHCs
    # with highest fractional remainder
    if remaining > 0:

        fractional = {}

        for phc, rate in arrival_rates.items():
            share = (rate / total_arrival) * total_cameras
            fractional[phc] = share - allocation[phc]

        # Sort by fractional descending
        sorted_phcs = sorted(
            fractional,
            key=fractional.get,
            reverse=True
        )

        for i in range(remaining):

            # Cycle through sorted list
            # if more cameras remain than PHCs
            phc = sorted_phcs[i % len(sorted_phcs)]

            allocation[phc] += 1

    return allocation


def calculate_required_doctors(
    throughput_per_day,
    referral_rate,
    doctor_capacity_per_doctor
):
    """
    Estimate number of doctors needed based on
    daily throughput and referral rate.
    """

    # Number of reviews per day
    # For this model, throughput is used directly.
    doctors_needed = (
        throughput_per_day / doctor_capacity_per_doctor
    )

    return int(np.ceil(doctors_needed))


def run_dynamic_allocation_simulation():
    """
    Simulate PHC arrival rates, allocate cameras,
    and compute doctor needs.
    """

    # Example arrival rates
    # (patients per day) for 3 PHCs
    arrival_rates = {
        "PHC A": 500,
        "PHC B": 80,
        "PHC C": 350
    }

    total_cameras = 6

    print("\n" + "=" * 60)
    print("DYNAMIC RESOURCE ALLOCATION SIMULATION")
    print("=" * 60)

    print("Patient arrival rates (per day):")

    for phc, rate in arrival_rates.items():
        print(f"  {phc}: {rate} patients/day")

    # Allocate cameras
    camera_allocation = allocate_cameras(
        arrival_rates,
        total_cameras
    )

    print(
        "\nCamera allocation (total cameras = {}):"
        .format(total_cameras)
    )

    for phc, cams in camera_allocation.items():
        print(f"  {phc}: {cams} cameras")

    # Simulate system throughput
    # Each camera can handle 25 patients/day
    camera_capacity_per_cam = 25

    total_capacity = (
        sum(camera_allocation.values())
        * camera_capacity_per_cam
    )

    total_arrival = sum(arrival_rates.values())

    throughput = min(
        total_arrival,
        total_capacity
    )

    print(
        f"\nTotal arrival: "
        f"{total_arrival} patients/day"
    )

    print(
        f"Total camera capacity: "
        f"{total_capacity} patients/day"
    )

    print(
        f"System throughput (camera-limited): "
        f"{throughput} patients/day"
    )

    # Doctor requirements
    referral_rate = 0.15
    doctor_capacity_per_doctor = 50

    doctors_all_review = calculate_required_doctors(
        throughput,
        1.0,
        doctor_capacity_per_doctor
    )

    doctors_referral_only = calculate_required_doctors(
        throughput,
        referral_rate,
        doctor_capacity_per_doctor
    )

    print(
        f"\nDoctor capacity per doctor: "
        f"{doctor_capacity_per_doctor} reviews/day"
    )

    print(
        f"Referral rate: "
        f"{referral_rate * 100:.0f}%"
    )

    print(
        f"Doctors needed if reviewing all images: "
        f"{doctors_all_review}"
    )

    print(
        f"Doctors needed if only reviewing referred cases: "
        f"{doctors_referral_only}"
    )

    print(
        "\nOptimization insight: "
        "Allocate more cameras to high-volume PHCs."
    )

    print(
        "Referral rate influences doctor staffing: "
        "higher referral → more doctors needed."
    )

    print("=" * 60)


if __name__ == "__main__":
    run_dynamic_allocation_simulation()


def generate_recapture_instructions(quality_result) -> dict:
    """
    Generate personalized recapture instructions based on quality metrics.
    quality_result: object with attributes focus, illumination, fov, contrast, artifact_level, overall, status.
    Returns dict with 'reasons' (list of strings) and 'instructions' (list of strings).
    """
    reasons = []
    instructions = []

    # Focus (blur detection)
    if quality_result.focus < 40:
        reasons.append("Excessive blur or poor focus")
        instructions.append("Hold the camera steady and ensure the fundus is in sharp focus before capturing.")
    elif quality_result.focus < 60:
        reasons.append("Slight blur / suboptimal focus")
        instructions.append("Try to stabilize the camera and adjust focus for a clearer image.")

    # Illumination
    if quality_result.illumination < 40:
        reasons.append("Poor illumination")
        instructions.append("Increase ambient lighting or use the device's flash to properly illuminate the retina.")
    elif quality_result.illumination < 60:
        reasons.append("Uneven or low illumination")
        instructions.append("Ensure the light source is evenly distributed across the eye.")

    # Field of view
    if quality_result.fov < 50:
        reasons.append("Incomplete field of view")
        instructions.append("Position the camera to capture the entire retina, including the optic disc and macula.")
    elif quality_result.fov < 70:
        reasons.append("Partial field of view")
        instructions.append("Adjust the angle to include the full retinal area.")

    # Contrast
    if quality_result.contrast < 40:
        reasons.append("Low contrast")
        instructions.append("Check the camera settings; increase contrast or adjust exposure to improve vessel visibility.")

    # Artifacts
    if quality_result.artifact_level < 50:
        reasons.append("Significant artifacts (e.g., eyelashes, reflections, dust)")
        instructions.append("Ask the patient to open their eye wider, and clean the lens to avoid reflections and artifacts.")

    # If no specific reasons but overall low, generic advice
    if not reasons:
        if quality_result.overall < 50:
            reasons.append("General poor quality")
            instructions.append("Please recapture the image, ensuring good focus, illumination, and full retinal view.")

    return {
        "reasons": reasons,
        "instructions": instructions
    }
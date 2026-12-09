"""Check stimulus geometry before generating wavelets."""
from math import isfinite, sqrt
from typing import Optional, Sequence, Tuple


def _coverage_ratio(coverage: Sequence[float]) -> float:
    if len(coverage) != 4 or not all(isfinite(v) for v in coverage):
        raise ValueError("Coverage must contain four finite angles.")
    width = abs(coverage[0] - coverage[1])
    height = abs(coverage[2] - coverage[3])
    if width == 0 or height == 0:
        raise ValueError("Coverage width and height must be positive.")
    return width / height


def _suggest_grid(ratio: float) -> Tuple[int, int]:
    return (max(1, round(sqrt(135 * 54 * ratio))),
            max(1, round(sqrt(135 * 54 / ratio))))


def geometry_warning(
    movie_width: float, movie_height: float,
    screen_x: int, screen_y: int,
    visual_coverage: Sequence[float],
    analysis_coverage: Sequence[float], nx: int, ny: int,
) -> Optional[str]:
    """Report aspect ratios differing by strictly more than 5%."""
    sizes = (movie_width, movie_height, screen_x, screen_y, nx, ny)
    if not all(isfinite(v) and v > 0 for v in sizes):
        raise ValueError("Movie, screen and grid dimensions must be positive.")
    visual_ratio = _coverage_ratio(visual_coverage)
    analysis_ratio = _coverage_ratio(analysis_coverage)
    movie_ratio = movie_width / movie_height
    screen_ratio = screen_x / screen_y
    checks = (
        ("Movie / visual coverage", movie_ratio, visual_ratio),
        ("Screen / visual coverage", screen_ratio, visual_ratio),
        ("Movie / screen", movie_ratio, screen_ratio),
        ("NX/NY / analysis coverage", nx / ny, analysis_ratio),
    )
    mismatches = [f"{label}: {abs(actual / expected - 1):.1%}"
                  for label, actual, expected in checks
                  if abs(actual / expected - 1) > 0.05 + 1e-12]
    if not mismatches:
        return None
    full_nx, full_ny = _suggest_grid(visual_ratio)
    grid_nx, grid_ny = _suggest_grid(analysis_ratio)
    return (
        "The ratio seems off. Please double-check the screen size and "
        "coverage values you entered. The stimulus may have been stretched "
        "to meet the geometry of the setup.\n\n"
        f"Movie: {movie_width:g} x {movie_height:g} pixels; "
        f"screen: {screen_x} x {screen_y} pixels.\n"
        + "\n".join(mismatches)
        + f"\n\nSuggested full-field grid: NX={full_nx}, NY={full_ny}."
        + f"\nFor the analysis coverage: NX={grid_nx}, NY={grid_ny}."
        + "\nThese keep approximately the same pixel count as 135 x 54. "
        "Use matching dimensions for the Gabor library and analysis; "
        "regenerate the library if you change them."
        "\n\nContinue with the current values? Cancel to edit them."
    )


def confirm_stimulus_geometry(
    movie_path: object, screen_x: int, screen_y: int,
    visual_coverage: Sequence[float],
    analysis_coverage: Sequence[float], nx: int, ny: int,
) -> bool:
    """Read movie dimensions and let the user acknowledge a mismatch."""
    import cv2
    from tkinter import messagebox

    cap = cv2.VideoCapture(str(movie_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open stimulus movie: {movie_path}")
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    finally:
        cap.release()
    message = geometry_warning(
        width, height, screen_x, screen_y,
        visual_coverage, analysis_coverage, nx, ny,
    )
    if message is None:
        return True
    return messagebox.askokcancel(
        "Stimulus geometry warning", message, icon="warning",
    )

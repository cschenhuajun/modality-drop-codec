from collections.abc import Iterable, Sequence
from .alignment import AlignmentParameters, AlignmentSufficientStatistics, frame_windows

def merge_alignment_statistics(
    statistics_rows: Iterable[AlignmentSufficientStatistics],
) -> AlignmentSufficientStatistics:
    """Merge additive frame statistics without revisiting image tensors."""
    rows = list(statistics_rows)
    if not rows:
        raise RuntimeError("cannot merge an empty alignment-statistics collection")
    return AlignmentSufficientStatistics(
        count=sum(row.count for row in rows),
        sum_x=sum(row.sum_x for row in rows),
        sum_y=sum(row.sum_y for row in rows),
        sum_xx=sum(row.sum_xx for row in rows),
        sum_xy=sum(row.sum_xy for row in rows),
    )


def fit_windowed_parameters(
    frame_statistics: Sequence[AlignmentSufficientStatistics],
    *,
    window_size: int,
) -> list[AlignmentParameters]:
    """Fit one 2-DOF affine transform for each non-overlapping frame window."""
    windows = frame_windows(len(frame_statistics), window_size)
    return [
        merge_alignment_statistics(frame_statistics[index] for index in window).fit(2)
        for window in windows
    ]

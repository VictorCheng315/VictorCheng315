"""A synthetic coupon campaign with selection bias and zero treatment effect."""
from statistics import mean

# Segment, received coupon, spending, number of households
cells = [("frequent", True, 100, 90), ("frequent", False, 100, 10),
         ("occasional", True, 20, 10), ("occasional", False, 20, 90)]

def spending(treated, segment=None):
    return mean(value for group, flag, value, count in cells
                if flag == treated and (segment is None or group == segment)
                for _ in range(count))

def difference(segment=None):
    return spending(True, segment) - spending(False, segment)

if __name__ == "__main__":
    adjusted = sum(count * difference(group) for group, _, _, count in cells)
    adjusted /= sum(row[3] for row in cells)
    print(f"Raw spending gap: ${difference():.2f}")
    print(f"Mix-adjusted gap: ${adjusted:.2f}")
    assert difference() == 64 and adjusted == 0

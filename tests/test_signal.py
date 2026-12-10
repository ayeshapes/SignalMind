from signalmind.signal import LOST_PER_PHASE, avg_delay, fixed_plan, webster_plan


def test_busier_approach_gets_more_green():
    cycle, greens = webster_plan([900, 450])
    assert greens[0] > greens[1]
    assert abs(sum(greens) + 2 * LOST_PER_PHASE - cycle) < 1e-9


def test_cycle_and_green_limits():
    cycle, greens = webster_plan([10, 0])
    assert cycle == 40
    assert min(greens) >= 7
    assert webster_plan([1500, 1500])[0] == 120


def test_delay_flags_oversaturation():
    delay, oversaturated = avg_delay([300, 300], *fixed_plan())
    assert delay > 0 and not oversaturated
    assert avg_delay([1500, 1500], *fixed_plan())[1]

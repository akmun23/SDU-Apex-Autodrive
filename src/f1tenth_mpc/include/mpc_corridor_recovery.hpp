#pragma once

#include <cmath>

// An outside initial footprint can return through the wall it overlaps.
// Once clear, that side obeys the same bounds as a plan starting inside.
class MpcCorridorRecovery
{
public:
    MpcCorridorRecovery(double right, double left) : returning_{right < 0., left < 0.} {}

    bool accepts(double right, double left, double tolerance, bool terminal)
    {
        return accepts_side(right, tolerance, terminal, returning_[0]) &&
               accepts_side(left, tolerance, terminal, returning_[1]);
    }

private:
    static bool accepts_side(double slack, double tolerance, bool terminal, bool &returning)
    {
        if (!std::isfinite(slack)) return false;
        returning = returning && slack < 0.;
        return returning ? !terminal : slack + tolerance >= 0.;
    }

    bool returning_[2];
};

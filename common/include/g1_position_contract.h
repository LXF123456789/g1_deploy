#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace g1_position_contract {
template<std::size_t N> struct Transform {
    std::array<double,N> lower{},upper{},rate{},offset{},scale{};
    double dt=.02;
    void Validate() const {
        if(!std::isfinite(dt)||dt<=0) throw std::runtime_error("Invalid position contract period");
        for(std::size_t i=0;i<N;++i)
            if(!std::isfinite(lower[i])||!std::isfinite(upper[i])||!std::isfinite(rate[i])||
               !std::isfinite(offset[i])||!std::isfinite(scale[i])||lower[i]>=upper[i]||
               rate[i]<=0||scale[i]<=0||offset[i]<lower[i]||offset[i]>upper[i])
                throw std::runtime_error("Invalid position contract vectors");
    }
    // This operation matches execution_contract.process_target. Input and
    // output actions use the same physical target encoding. Applying the same
    // transform twice with the SAME previous command is idempotent.
    template<class T> std::array<T,N> Process(const std::array<T,N>& action,
                                             const std::array<T,N>& previous_action) const {
        std::array<T,N> output{};
        for(std::size_t i=0;i<N;++i){
            const double previous=offset[i]+scale[i]*previous_action[i];
            if(!std::isfinite(action[i])||!std::isfinite(previous)||
               previous<lower[i]-1e-6||previous>upper[i]+1e-6)
                throw std::runtime_error("Nonfinite action or unsafe previous command");
            double target=std::clamp(offset[i]+scale[i]*action[i],lower[i],upper[i]);
            target=std::clamp(target,previous-rate[i]*dt,previous+rate[i]*dt);
            output[i]=static_cast<T>((target-offset[i])/scale[i]);
        }
        return output;
    }
};
} // namespace g1_position_contract

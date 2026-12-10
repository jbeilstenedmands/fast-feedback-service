#pragma once

#include "refiner/cell_parameterisation.hpp"
#include "refiner/orientation_parameterisation.hpp"
#include "mosaicity_parameterisation.hpp"

using ParameterVector = Eigen::VectorXd;

class SSXCrystalModel {

    // A model that combines a mosaicity parameterisation and cell U and B parameterisations.

    // One model per crystal, shared by reference across "Reflection" objects.

    // Owns the mosaicity parameterisation and U, B Parameterisations.
    public:
        SSXCrystalModel(Crystal& crystal, double sigma_b): U_model(crystal), B_model(crystal) {
            M_model = Simple6MosaicityParameterisation::from_sigma_d(sigma_b);
        }
        SSXCrystalModel(Crystal& crystal, Simple6MosaicityParameterisation M): U_model(crystal), B_model(crystal), M_model(M) {}

        std::size_t n_params(){
            return 6;
        }

        OrientationParameterisation& Uparam(){
            return U_model;
        }

        CellParameterisation& Bparam(){
            return B_model;
        }

        Simple6MosaicityParameterisation& Mparam(){
            return M_model;
        }

        ParameterVector parameters(){
            return M_model.parameters();
        }

        void set_parameters(ParameterVector p){
            return M_model.set_parameters(p);
        }

    private:
        OrientationParameterisation U_model;
        CellParameterisation B_model;
        Simple6MosaicityParameterisation M_model;
};
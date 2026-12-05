#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "Optimizer.h"

using namespace std;
using namespace beednn;

void test(bool condition, const char* message)
{
    if (!condition)
    {
        cout << "Test failed: " << message << endl;
        exit(-1);
    }
}

float rosenbrock(const MatrixFloat& w)
{
    const float x = w(0);
    const float y = w(1);
    const float dx = y - x * x;
    return (1.f - x) * (1.f - x) + 100.f * dx * dx;
}

MatrixFloat rosenbrockGradient(const MatrixFloat& w)
{
    const float x = w(0);
    const float y = w(1);
    MatrixFloat gradient(1, 2);
    gradient(0) = -2.f * (1.f - x) - 400.f * x * (y - x * x);
    gradient(1) = 200.f * (y - x * x);
    return gradient;
}

float rosenbrockLearningRate(const string& name)
{
    if (name == "Adagrad" || name == "Adadelta") return 0.1f;
    if (name == "AdaBelief" || name == "AdaBound" ||
        name == "Adam" || name == "AdamW" || name == "Amsgrad" ||
        name == "Nadam" || name == "RAdam" || name == "Adamax") return 0.001f;
    if (name == "RMSProp") return 0.0005f;
    if (name == "LAMB") return 0.0005f;
    if (name == "Lion") return 0.0001f;
    if (name == "Lookahead" || name == "Sophia") return 0.001f;
    if (name == "FTRL") return 0.01f;
    if (name == "RPROP-" || name == "iRPROP-") return 0.01f;
    if (name == "Muon") return 0.001f;
    if (name == "Momentum" || name == "MomentumNg" ||
        name == "Nesterov") return 0.00005f;
    if (name == "Step") return 0.0001f;
    if (name == "SGD") return 0.0001f;
    return 0.001f;
}

int main()
{
    const vector<string> names = {
        "None", "Step", "SGD", "Momentum", "MomentumNg", "Nesterov",
        "Adagrad", "Adadelta", "AdaBelief", "AdaBound", "RMSProp",
        "Adam", "AdamW", "Amsgrad", "Nadam", "RAdam", "Adamax",
        "LAMB", "Lion", "Lookahead", "Sophia", "FTRL",
        "RPROP-", "iRPROP-", "Muon"
    };

    vector<string> available;
    list_optimizers_available(available);
    test(available.size() == names.size(),
        "optimizer registry count should include all named optimizers");

    for (const string& name : names)
    {
        Optimizer* optimizer = create_optimizer(name);
        test(optimizer != nullptr, ("missing optimizer factory: " + name).c_str());
        test(optimizer->name() == name, ("optimizer name mismatch: " + name).c_str());

        Optimizer* clone = optimizer->clone();
        test(clone != nullptr, ("optimizer clone failed: " + name).c_str());
        test(clone->name() == name, ("optimizer clone name mismatch: " + name).c_str());
        delete clone;

        delete optimizer;
    }

    test(create_optimizer("AdaDelta") != nullptr,
        "AdaDelta alias should be accepted");
    delete create_optimizer("AdaDelta");

    {
        unique_ptr<Optimizer> adam(create_optimizer("Adam"));
        adam->set_learningrate(0.1f);
        MatrixFloat w(1, 1);
        w(0) = 1.f;
        MatrixFloat gradient(1, 1);
        gradient(0) = 1.f;
        adam->optimize(w, gradient);
        test(fabs(w(0) - 0.9f) < 1.e-6f,
            "Adam first step should apply the bias-corrected gradient update");

        unique_ptr<Optimizer> adamClone(adam->clone());
        MatrixFloat clonedW(1, 1);
        clonedW(0) = w(0);
        adam->optimize(w, gradient);
        adamClone->optimize(clonedW, gradient);
        test(fabs(w(0) - clonedW(0)) < 1.e-6f,
            "Adam clones should preserve optimizer state");
    }

    {
        unique_ptr<Optimizer> adamw(create_optimizer("AdamW"));
        adamw->set_params(0.1f, 0.01f, -1.f);
        MatrixFloat w(1, 1);
        w(0) = 1.f;
        MatrixFloat gradient(1, 1);
        gradient(0) = 0.f;
        adamw->optimize(w, gradient);
        test(fabs(w(0) - 0.999f) < 1.e-6f,
            "AdamW should subtract decoupled weight decay");

        unique_ptr<Optimizer> adamwClone(adamw->clone());
        MatrixFloat clonedW(1, 1);
        clonedW(0) = w(0);
        MatrixFloat secondGradient(1, 1);
        secondGradient(0) = 0.f;
        adamw->optimize(w, secondGradient);
        adamwClone->optimize(clonedW, secondGradient);
        test(fabs(w(0) - clonedW(0)) < 1.e-6f,
            "AdamW clones should preserve optimizer state");
    }

    const vector<string> newNames = {
        "Adadelta", "AdaBelief", "AdaBound", "RAdam",
        "LAMB", "Lion", "Lookahead", "Sophia", "FTRL"
    };

    for (const string& name : newNames)
    {
        Optimizer* optimizer = create_optimizer(name);
        optimizer->set_learningrate(0.05f);
        MatrixFloat w(1, 1);
        w(0) = 1.f;

        for (int i = 0; i < 100; ++i)
        {
            MatrixFloat dw(1, 1);
            dw(0) = w(0);
            optimizer->optimize(w, dw);
        }

        test(std::isfinite(w(0)), ("optimizer produced NaN: " + name).c_str());
        test(w(0) < 1.f, ("optimizer did not reduce a positive-gradient objective: " + name).c_str());
        delete optimizer;
    }

    for (const string& name : names)
    {
        if (name == "None")
            continue;

        unique_ptr<Optimizer> optimizer(create_optimizer(name));
        test(optimizer != nullptr, ("Rosenbrock optimizer factory failed: " + name).c_str());
        optimizer->set_learningrate(rosenbrockLearningRate(name));

        MatrixFloat w(1, 2);
        w(0) = -1.2f;
        w(1) = 1.f;
        const float initialValue = rosenbrock(w);

        for (int iteration = 0; iteration < 5000; ++iteration)
        {
            MatrixFloat gradient = rosenbrockGradient(w);
            optimizer->optimize(w, gradient);
            test(std::isfinite(w(0)) && std::isfinite(w(1)),
                ("Rosenbrock optimizer produced NaN: " + name).c_str());
        }

        const float finalValue = rosenbrock(w);
        test(finalValue < initialValue,
            ("Rosenbrock objective did not decrease: " + name).c_str());
        test(finalValue < 100.f,
            ("Rosenbrock objective remained far from the minimum: " + name).c_str());
    }

    cout << "Optimizer test passed." << endl;
    return 0;
}

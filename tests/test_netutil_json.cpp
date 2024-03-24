#include "NetUtil.h"
#include "Net.h"
#include "NetTrain.h"
#include "LayerDense.h"
#include "Matrix.h"

#include <cstdio>
#include <cstdlib>

using namespace beednn;

int main()
{
    const char* file = "bee_dnn_roundtrip_test.json";

    Net original;
    original.add(new LayerDense(2, 1));
    original.set_classification_mode(false);
    LayerDense& dense = static_cast<LayerDense&>(original.layer(0));
    dense.weights()[0]->setConstant(2.f);
    dense.biases()[0]->setConstant(-1.f);

    NetTrain params;
    params.set_optimizer("SGD");
    params.set_epochs(7);
    params.set_learningrate(0.25f);
    params.set_batchsize(16);

    NetUtil::save(file, original, params);

    Net restored;
    NetTrain restoredParams;
    if (!NetUtil::load(file, restored, restoredParams))
        return 1;

    if (restored.size() != 1)
        return 2;
    if (restored.is_classification_mode())
        return 3;
    if (restoredParams.get_optimizer() != "SGD")
        return 4;
    if (restoredParams.get_epochs() != 7)
        return 5;

    LayerDense& restoredDense = static_cast<LayerDense&>(restored.layer(0));
    if (restoredDense.weights()[0]->size() != 2)
        return 6;
    if ((*restoredDense.weights()[0])(0) != 2.f || (*restoredDense.weights()[0])(1) != 2.f)
        return 7;
    if ((*restoredDense.biases()[0])(0) != -1.f)
        return 8;

    std::remove(file);
    return 0;
}

/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include "Optimizer.h"

#include <cassert>
#include <cmath>

using namespace std;
namespace beednn {

//////////////////////////////////////////////////////////
Optimizer::Optimizer()
{
    _fLearningRate= -1.f;
    _fDecay= -1.f;
    _fMomentum = -1.f;
}
//////////////////////////////////////////////////////////
Optimizer::~Optimizer()
{}
//////////////////////////////////////////////////////////
void Optimizer::set_learningrate(float fLearningRate)  //-1.f is for default params
{
    _fLearningRate = fLearningRate;
    init();
}
//////////////////////////////////////////////////////////
float Optimizer::get_learningrate()  //-1.f is for default params
{
    return _fLearningRate;
}
//////////////////////////////////////////////////////////
void Optimizer::set_params(float fLearningRate, float fDecay, float fMomentum)  //-1.f is for default params
{
    _fLearningRate = fLearningRate;
    _fDecay = fDecay;
    _fMomentum = fMomentum;

    init();
}
//////////////////////////////////////////////////////////
class OptimizerNone : public Optimizer // placeholder for no optimizer
{
public:
    OptimizerNone() :Optimizer()
    {}

    ~OptimizerNone() override
    {}

    Optimizer* clone() override
    {
        return new OptimizerNone;
    }

    string name() const override
    {
        return "None";
    }

    virtual void init() override
    { }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        (void)w;
        (void)dw;
    }
};
//////////////////////////////////////////////////////////
class OptimizerStep : public Optimizer
{
public:
    OptimizerStep():Optimizer()
    {}

    ~OptimizerStep() override
    {}

    Optimizer* clone() override
    {
        auto pOpt=new OptimizerStep;
        pOpt->_fLearningRate = _fLearningRate;
        return pOpt;
    }

    string name() const override
    {
        return "Step";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.1f;
    }

    virtual void optimize(MatrixFloat& w,const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // Vanilla step update
        //  x =x -learning_rate * gradient_direction
        w -=  dw.cwiseSign() * _fLearningRate ;
    }
};
//////////////////////////////////////////////////////////
class OptimizerSGD : public Optimizer
{
public:
    OptimizerSGD() :Optimizer()
    {}

    ~OptimizerSGD() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerSGD;
        pOpt->_fLearningRate = _fLearningRate;
        return pOpt;
    }

    string name() const override
    {
        return "SGD";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.01f;
    }

    virtual void optimize(MatrixFloat& w,const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // Vanilla update
        //  x += -learning_rate * dx
        w -=  dw * _fLearningRate ;
    }
};
//////////////////////////////////////////////////////////
// Momentum from https://cs231n.github.io/neural-networks-3/#sgd
// simplified version of momentum, (avoid one mult)
class OptimizerMomentum : public Optimizer
{
public:
    OptimizerMomentum() :Optimizer()
    {}

    ~OptimizerMomentum() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerMomentum;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fMomentum = _fMomentum;
        return pOpt;
    }

    string name() const override
    {
        return "Momentum";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.01f;
        if (_fMomentum == -1.f) _fMomentum = 0.9f;

        _v.resize(0,0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init _V if needed
        if (_v.size() == 0)
            _v.setZero(w.rows(),w.cols());

        _v = _v*_fMomentum + dw*_fLearningRate;
        w -= _v;
    }
private:
    MatrixFloat _v;
};

//////////////////////////////////////////////////////////
// Momentum from https://cs231n.github.io/neural-networks-3/#sgd
// Andrew Ng version
class OptimizerMomentumNg : public Optimizer
{
public:
    OptimizerMomentumNg() :Optimizer()
    {}

    ~OptimizerMomentumNg() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerMomentumNg;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fMomentum = _fMomentum;
        return pOpt;
    }

    string name() const override
    {
        return "MomentumNg";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.1f; // lr can be high here
        if (_fMomentum == -1.f) _fMomentum = 0.9f;

        _v.resize(0,0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init _V if needed
        if (_v.size() == 0)
            _v=dw;

        _v = _v*_fMomentum + dw*(1.f-_fMomentum); // recursive averaging
        w -= _v*_fLearningRate;
    }
private:
    MatrixFloat _v;
};

//////////////////////////////////////////////////////////
// Nesterov from https://cs231n.github.io/neural-networks-3/#sgd
class OptimizerNesterov : public Optimizer
{
public:
    OptimizerNesterov() :Optimizer()
    {}

    ~OptimizerNesterov() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerNesterov;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fMomentum = _fMomentum;
        return pOpt;
    }

    string name() const override
    {
        return "Nesterov";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.01f;
        if (_fMomentum == -1.f) _fMomentum = 0.9f;

        _v.resize(0, 0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init _V if needed
        if (_v.size() == 0)
            _v.setZero(w.rows(), w.cols());

        _v_prev = _v;
        _v = _v*_fMomentum - dw*_fLearningRate ;
        w += -_v_prev*(_fMomentum) + _v*(1.f + _fMomentum) ;
    }
private:
    MatrixFloat _v, _v_prev;
};
//////////////////////////////////////////////////////////////////////////////
class OptimizerAdagrad : public Optimizer
{
public:
    OptimizerAdagrad() :Optimizer()
    {}

    ~OptimizerAdagrad() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerAdagrad;
        pOpt->_fLearningRate = _fLearningRate;
        return pOpt;
    }

    string name() const override
    {
        return "Adagrad";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f)
            _fLearningRate = 0.001f;

        _cache.resize(0,0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init _cache if needed
        if (_cache.size() == 0)
            _cache.setZero(dw.rows(), dw.cols());

        // cache += dx**2
        // x += - learning_rate * dx / (np.sqrt(cache) + eps)

        _cache +=dw.cwiseAbs2();
        w += dw.cwiseQuotient(_cache.cwiseSqrt().cwiseMax(1.e-8f))*(-_fLearningRate);
    }
private:
    MatrixFloat _cache;
};
//////////////////////////////////////////////////////////
class OptimizerRMSProp : public Optimizer
{
public:
    OptimizerRMSProp() :Optimizer()
    {}

    ~OptimizerRMSProp() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerRMSProp;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fDecay = _fDecay;
        return pOpt;
    }

    string name() const override
    {
        return "RMSProp";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.01f;
        if (_fDecay == -1.f) _fDecay = 0.99f;

        _cache.resize(0,0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init _cache if needed
        if (_cache.size() == 0)
            _cache.setZero(dw.rows(), dw.cols());

        // cache = decay_rate * cache + (1 - decay_rate) * dx**2
        // x += - learning_rate * dx / (np.sqrt(cache) + eps)
        _cache =_cache*_fDecay+dw.cwiseAbs2()*(1.f-_fDecay);
        w += dw.cwiseQuotient(_cache.cwiseSqrt().cwiseMax(1.e-8f))*(-_fLearningRate);
    }
private:
    MatrixFloat _cache;
};
//////////////////////////////////////////////////////////
//from https ://towardsdatascience.com/adam-latest-trends-in-deep-learning-optimization-6be9a291375c
class OptimizerAdam : public Optimizer
{
public:
    OptimizerAdam() :Optimizer()
    {
        beta1=0.9f;
        beta2=0.999f;
        beta1_prod = 0.f;
        beta2_prod = 0.f;
    }

    ~OptimizerAdam() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerAdam;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fDecay = _fDecay;
        pOpt->_fMomentum = _fMomentum;
        pOpt->_m = _m;
        pOpt->_v = _v;
        pOpt->beta1_prod = beta1_prod;
        pOpt->beta2_prod = beta2_prod;
        return pOpt;
    }

    string name() const override
    {
        return "Adam";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f)
            _fLearningRate = 0.001f;

        _m.resize(0,0);
        _v.resize(0,0);

        beta1_prod=beta1;
        beta2_prod=beta2;
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init _m and _v if needed
        if (_v.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _v.setZero(dw.rows(), dw.cols());
        }

        // Adam, with first step bias correction
        float invBeta2 = 1.f / (1.f - beta2_prod);

        _m=_m*beta1+dw*(1.f-beta1);
        _v=_v*beta2+dw.cwiseAbs2()*(1.f-beta2);
        MatrixFloat denominator = (_v * invBeta2).cwiseSqrt();
        for (Index i = 0; i < denominator.size(); ++i)
            denominator(i) += 1.e-8f;
        w -= _m.cwiseQuotient(denominator) * (_fLearningRate/(1.f-beta1_prod));

        beta1_prod*=beta1;
        beta2_prod*=beta2;
    }
private:
    MatrixFloat _m, _v;
    float beta1, beta2, beta1_prod, beta2_prod;
};
/////////////////////////////////////////////////////////////////////////////////////
class OptimizerAdamW : public Optimizer
{
public:
    OptimizerAdamW() :Optimizer()
    {
        beta1 = 0.9f;
        beta2 = 0.999f;
        beta1_prod = 0.f;
        beta2_prod = 0.f;
        lambda_regul = 0.000001f;
    }

    ~OptimizerAdamW() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerAdamW;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fDecay = _fDecay;
        pOpt->_fMomentum = _fMomentum;
        pOpt->_m = _m;
        pOpt->_v = _v;
        pOpt->beta1_prod = beta1_prod;
        pOpt->beta2_prod = beta2_prod;
        return pOpt;
    }

    string name() const override
    {
        return "AdamW";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f)
            _fLearningRate = 0.001f;

        _m.resize(0, 0);
        _v.resize(0, 0);

        beta1_prod = beta1;
        beta2_prod = beta2;
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init _m and _v if needed
        if (_v.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _v.setZero(dw.rows(), dw.cols());
        }

        float invBeta2 = 1.f / (1.f - beta2_prod);

        _m = _m * beta1 + dw * (1.f - beta1);
        _v = _v * beta2 + dw.cwiseAbs2()*(1.f - beta2);
        MatrixFloat denominator = (_v * invBeta2).cwiseSqrt();
        for (Index i = 0; i < denominator.size(); ++i)
            denominator(i) += 1.e-8f;
        w -= _m.cwiseQuotient(denominator) * (_fLearningRate / (1.f - beta1_prod));

        float weightDecay = (_fDecay != -1.f) ? _fDecay : lambda_regul;
        w -= w * (_fLearningRate * weightDecay);

        beta1_prod *= beta1;
        beta2_prod *= beta2;
    }
private:
    MatrixFloat _m, _v;
    float beta1, beta2, beta1_prod, beta2_prod, lambda_regul;
};
//////////////////////////////////////////////////////////
class OptimizerAmsgrad : public Optimizer
{
public:
    OptimizerAmsgrad() :Optimizer()
    {
        beta1 = 0.9f;
        beta2 = 0.999f;
    }

    ~OptimizerAmsgrad() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerAmsgrad;
        pOpt->_fLearningRate = _fLearningRate;
        return pOpt;
    }

    string name() const override
    {
        return "Amsgrad";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f)
            _fLearningRate = 0.01f;

        _v.resize(0, 0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init if needed
        if (_v.size() == 0)
        {
            _v.setZero(dw.rows(), dw.cols());
            _v_hat.setZero(dw.rows(), dw.cols());
            _m.setZero(dw.rows(), dw.cols());
        }

        _m = _m * beta1 + dw * (1.f - beta1);
        _v = _v * beta2 + dw.cwiseAbs2()*(1.f - beta2);
        _v_hat = _v.cwiseMax(_v_hat);

        w -= (_m.cwiseQuotient(_v_hat.cwiseSqrt().cwiseMax(1.e-8f)))*_fLearningRate;
    }
private:
    MatrixFloat _m, _v,_v_hat;
    float beta1, beta2;
};
/////////////////////////////////////////////////////////////////////////////////////
class OptimizerNadam : public Optimizer
{
public:
    OptimizerNadam() :Optimizer()
    {
        _fLearningRate =0.001f;
        beta1=0.9f;
        beta2=0.999f;
        beta1_prod = 0.f;
        beta2_prod = 0.f;
    }

    ~OptimizerNadam() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerNadam;
        pOpt->_fLearningRate = _fLearningRate;
        return pOpt;
    }

    string name() const override
    {
        return "Nadam";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.002f;

        _m.resize(0,0);
        _v.resize(0,0);

        beta1_prod=beta1;
        beta2_prod=beta2;
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        // init _m and _v if needed
        if (_v.size() == 0)
        {

            _m.setZero(dw.rows(), dw.cols());
            _v.setZero(dw.rows(), dw.cols());
        }

        // Nadam
        //m = beta1*m + (1-beta1)*dx
        //v = beta2*v + (1-beta2)*(dx**2)
        // w += (_m*beta1+dw*(1-beta1)/(1-beta1_prod) )*(-fLearningRate)/(sqrt(_v+epsilon));
        //beta1_prod*=beta1;
        //beta2_prod*=beta2;
        //alpha == learning_grate

        _m=_m*beta1+dw*(1.f-beta1);
        _v=_v*beta2+dw.cwiseAbs2()*(1.f-beta2);
        w += (_m*beta1+dw*(1.f-beta1)/(1.f-beta1_prod)  ).cwiseQuotient(_v.cwiseSqrt().cwiseMax(1.e-8f))*(-_fLearningRate);
        beta1_prod*=beta1;
        beta2_prod*=beta2;
    }
private:
    MatrixFloat _m, _v;
    float beta1, beta2, beta1_prod, beta2_prod;
};
//////////////////////////////////////////////////////////
// Adamax from http://ruder.io/optimizing-gradient-descent/index.html#adamax
class OptimizerAdamax : public Optimizer
{
public:
    OptimizerAdamax() :Optimizer()
    {
        _fLearningRate =0.002f;
        beta1=0.9f;
        beta2=0.999f;
        beta1_prod = 0.f;
    }

    ~OptimizerAdamax() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerAdamax;
        pOpt->_fLearningRate = _fLearningRate;
        return pOpt;
    }

    string name() const override
    {
        return "Adamax";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.001f;

        _m.resize(0,0);
        _u.resize(0,0);

        beta1_prod=beta1;
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        // init _m and _v if needed
        if (_u.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _u.setZero(dw.rows(), dw.cols());
        }

        //m = beta1*m + (1-beta1)*dw
        //u=max(b2*u,abs(dw))
        //W+=((-alpha)/(1-beta1_prod))*(m/(max(u,eps)))
        //beta1_prod*=beta1;
        //alpha == learning_grate

        _m=_m*beta1+dw*(1.f-beta1);
        _u=(_u*beta2).cwiseMax(dw.cwiseAbs());
        w += _m.cwiseQuotient(_u.cwiseMax(1.e-8f))*(-_fLearningRate/(1.f-beta1_prod));
        beta1_prod*=beta1;
    }
private:
    MatrixFloat _m, _u;
    float beta1, beta2, beta1_prod;
};
//////////////////////////////////////////////////////////
class OptimizerAdadelta : public Optimizer
{
public:
    OptimizerAdadelta():Optimizer()
    {
        rho = 0.95f;
        epsilon = 1.e-6f;
    }

    ~OptimizerAdadelta() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerAdadelta;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fDecay = _fDecay;
        pOpt->_fMomentum = _fMomentum;
        pOpt->_eg = _eg;
        pOpt->_edelta = _edelta;
        return pOpt;
    }

    string name() const override { return "Adadelta"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 1.f;
        _eg.resize(0, 0);
        _edelta.resize(0, 0);
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());
        if (_eg.size() == 0)
        {
            _eg.setZero(dw.rows(), dw.cols());
            _edelta.setZero(dw.rows(), dw.cols());
        }

        _eg = _eg * rho + dw.cwiseAbs2() * (1.f - rho);
        MatrixFloat delta = (_edelta.cwiseMax(epsilon).cwiseSqrt()
            .cwiseQuotient(_eg.cwiseMax(epsilon).cwiseSqrt()))
            .cwiseProduct(dw);
        w -= delta * _fLearningRate;
        _edelta = _edelta * rho + delta.cwiseAbs2() * (1.f - rho);
    }

private:
    MatrixFloat _eg, _edelta;
    float rho, epsilon;
};
//////////////////////////////////////////////////////////
class OptimizerAdaBelief : public Optimizer
{
public:
    OptimizerAdaBelief():Optimizer()
    {
        beta1 = 0.9f;
        beta2 = 0.999f;
        beta1_prod = beta1;
        beta2_prod = beta2;
        epsilon = 1.e-8f;
    }

    ~OptimizerAdaBelief() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerAdaBelief;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_m = _m;
        pOpt->_s = _s;
        pOpt->beta1_prod = beta1_prod;
        pOpt->beta2_prod = beta2_prod;
        return pOpt;
    }

    string name() const override { return "AdaBelief"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.001f;
        _m.resize(0, 0);
        _s.resize(0, 0);
        beta1_prod = beta1;
        beta2_prod = beta2;
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        if (_m.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _s.setZero(dw.rows(), dw.cols());
        }
        _m = _m * beta1 + dw * (1.f - beta1);
        MatrixFloat residual = dw - _m;
        _s = _s * beta2 + residual.cwiseAbs2() * (1.f - beta2);
        MatrixFloat mHat = _m / (1.f - beta1_prod);
        MatrixFloat sHat = _s / (1.f - beta2_prod);
        w -= mHat.cwiseQuotient(sHat.cwiseSqrt().cwiseMax(epsilon)) * _fLearningRate;
        beta1_prod *= beta1;
        beta2_prod *= beta2;
    }

private:
    MatrixFloat _m, _s;
    float beta1, beta2, beta1_prod, beta2_prod, epsilon;
};
//////////////////////////////////////////////////////////
class OptimizerAdaBound : public Optimizer
{
public:
    OptimizerAdaBound():Optimizer()
    {
        beta1 = 0.9f;
        beta2 = 0.999f;
        beta1_prod = beta1;
        beta2_prod = beta2;
        epsilon = 1.e-8f;
    }

    ~OptimizerAdaBound() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerAdaBound;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_m = _m;
        pOpt->_v = _v;
        pOpt->beta1_prod = beta1_prod;
        pOpt->beta2_prod = beta2_prod;
        pOpt->step = step;
        return pOpt;
    }

    string name() const override { return "AdaBound"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.001f;
        _m.resize(0, 0);
        _v.resize(0, 0);
        beta1_prod = beta1;
        beta2_prod = beta2;
        step = 0;
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        if (_m.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _v.setZero(dw.rows(), dw.cols());
        }
        step++;
        _m = _m * beta1 + dw * (1.f - beta1);
        _v = _v * beta2 + dw.cwiseAbs2() * (1.f - beta2);
        MatrixFloat mHat = _m / (1.f - beta1_prod);
        MatrixFloat vHat = _v / (1.f - beta2_prod);
        MatrixFloat denom = vHat.cwiseSqrt().cwiseMax(epsilon);
        float finalLr = _fLearningRate;
        float lower = 0.1f;
        float upper = 0.1f + (step > 0 ? 0.9f / (1.f + 0.001f * step) : 0.9f);
        MatrixFloat finalDenom = denom.cwiseMax(lower).cwiseMin(upper);
        w -= mHat.cwiseQuotient(finalDenom) * finalLr;
        beta1_prod *= beta1;
        beta2_prod *= beta2;
    }

private:
    MatrixFloat _m, _v;
    float beta1, beta2, beta1_prod, beta2_prod, epsilon;
    int step;
};
//////////////////////////////////////////////////////////
class OptimizerRAdam : public Optimizer
{
public:
    OptimizerRAdam():Optimizer()
    {
        beta1 = 0.9f;
        beta2 = 0.999f;
        beta1_prod = beta1;
        beta2_prod = beta2;
        epsilon = 1.e-8f;
        step = 0;
    }

    ~OptimizerRAdam() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerRAdam;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_m = _m;
        pOpt->_v = _v;
        pOpt->beta1_prod = beta1_prod;
        pOpt->beta2_prod = beta2_prod;
        pOpt->step = step;
        return pOpt;
    }

    string name() const override { return "RAdam"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.001f;
        _m.resize(0, 0);
        _v.resize(0, 0);
        beta1_prod = beta1;
        beta2_prod = beta2;
        step = 0;
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        if (_m.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _v.setZero(dw.rows(), dw.cols());
        }
        step++;
        _m = _m * beta1 + dw * (1.f - beta1);
        _v = _v * beta2 + dw.cwiseAbs2() * (1.f - beta2);
        MatrixFloat mHat = _m / (1.f - beta1_prod);
        float rhoInf = 2.f / (1.f - beta2) - 1.f;
        float rho = rhoInf - 2.f * step * beta2_prod / (1.f - beta2_prod);
        if (rho > 5.f)
        {
            float rect = std::sqrt((rho - 4.f) * (rho - 2.f) * rhoInf /
                ((rhoInf - 4.f) * (rhoInf - 2.f) * rho));
            w -= mHat.cwiseQuotient(
                (_v / (1.f - beta2_prod)).cwiseSqrt().cwiseMax(epsilon))
                * (_fLearningRate * rect);
        }
        else
        {
            w -= mHat * _fLearningRate;
        }
        beta1_prod *= beta1;
        beta2_prod *= beta2;
    }

private:
    MatrixFloat _m, _v;
    float beta1, beta2, beta1_prod, beta2_prod, epsilon;
    int step;
};
//////////////////////////////////////////////////////////
class OptimizerLamb : public Optimizer
{
public:
    OptimizerLamb():Optimizer() {}
    ~OptimizerLamb() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerLamb;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fDecay = _fDecay;
        pOpt->_m = _m;
        pOpt->_v = _v;
        pOpt->beta1_prod = beta1_prod;
        pOpt->beta2_prod = beta2_prod;
        return pOpt;
    }

    string name() const override { return "LAMB"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.001f;
        _m.resize(0, 0);
        _v.resize(0, 0);
        beta1_prod = beta1;
        beta2_prod = beta2;
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        if (_m.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _v.setZero(dw.rows(), dw.cols());
        }
        _m = _m * beta1 + dw * (1.f - beta1);
        _v = _v * beta2 + dw.cwiseAbs2() * (1.f - beta2);
        MatrixFloat mHat = _m / (1.f - beta1_prod);
        MatrixFloat vHat = _v / (1.f - beta2_prod);
        float weightDecay = (_fDecay > 0.f) ? _fDecay : 0.01f;
        MatrixFloat update = mHat.cwiseQuotient(vHat.cwiseSqrt().cwiseMax(1.e-8f));
        update += w * weightDecay;
        float wNorm = w.norm();
        float uNorm = update.norm();
        float ratio = wNorm / std::max(uNorm, 1.e-8f);
        w -= update * (_fLearningRate * ratio);
        beta1_prod *= beta1;
        beta2_prod *= beta2;
    }

private:
    MatrixFloat _m, _v;
    float beta1 = 0.9f, beta2 = 0.999f;
    float beta1_prod = 0.9f, beta2_prod = 0.999f;
};
//////////////////////////////////////////////////////////
class OptimizerLion : public Optimizer
{
public:
    OptimizerLion():Optimizer() {}
    ~OptimizerLion() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerLion;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fDecay = _fDecay;
        pOpt->_m = _m;
        return pOpt;
    }

    string name() const override { return "Lion"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.0001f;
        _m.resize(0, 0);
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        if (_m.size() == 0) _m.setZero(dw.rows(), dw.cols());
        MatrixFloat update = _m * beta1 + dw * (1.f - beta1);
        float weightDecay = (_fDecay > 0.f) ? _fDecay : 0.01f;
        w -= w * (_fLearningRate * weightDecay);
        w -= update.cwiseSign() * _fLearningRate;
        _m = _m * beta2 + dw * (1.f - beta2);
    }

private:
    MatrixFloat _m;
    float beta1 = 0.9f, beta2 = 0.99f;
};
//////////////////////////////////////////////////////////
class OptimizerLookahead : public Optimizer
{
public:
    OptimizerLookahead():Optimizer() {}
    ~OptimizerLookahead() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerLookahead;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_slow = _slow;
        pOpt->_m = _m;
        pOpt->_v = _v;
        pOpt->_step = _step;
        pOpt->_beta1Prod = _beta1Prod;
        pOpt->_beta2Prod = _beta2Prod;
        return pOpt;
    }

    string name() const override { return "Lookahead"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.001f;
        _slow.resize(0, 0);
        _m.resize(0, 0);
        _v.resize(0, 0);
        _step = 0;
        _beta1Prod = 0.9f;
        _beta2Prod = 0.999f;
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        if (_m.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _v.setZero(dw.rows(), dw.cols());
            _slow = w;
        }
        _m = _m * 0.9f + dw * 0.1f;
        _v = _v * 0.999f + dw.cwiseAbs2() * 0.001f;
        w -= _m.cwiseQuotient(
            (_v / (1.f - _beta2Prod)).cwiseSqrt().cwiseMax(1.e-8f))
            * (_fLearningRate / (1.f - _beta1Prod));
        _beta1Prod *= 0.9f;
        _beta2Prod *= 0.999f;
        _step++;
        if (_step % 5 == 0)
        {
            _slow += (w - _slow) * 0.5f;
            w = _slow;
        }
    }

private:
    MatrixFloat _slow, _m, _v;
    int _step;
    float _beta1Prod, _beta2Prod;
};
//////////////////////////////////////////////////////////
class OptimizerSophia : public Optimizer
{
public:
    OptimizerSophia():Optimizer() {}
    ~OptimizerSophia() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerSophia;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_m = _m;
        pOpt->_h = _h;
        return pOpt;
    }

    string name() const override { return "Sophia"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.001f;
        _m.resize(0, 0);
        _h.resize(0, 0);
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        if (_m.size() == 0)
        {
            _m.setZero(dw.rows(), dw.cols());
            _h.setZero(dw.rows(), dw.cols());
        }
        _m = _m * 0.9f + dw * 0.1f;
        _h = _h * 0.99f + dw.cwiseAbs2() * 0.01f;
        MatrixFloat update = _m.cwiseQuotient(_h.cwiseMax(1.e-6f));
        w -= update.cwiseMax(-0.1f).cwiseMin(0.1f) * _fLearningRate;
    }

private:
    MatrixFloat _m, _h;
};
//////////////////////////////////////////////////////////
class OptimizerFTRL : public Optimizer
{
public:
    OptimizerFTRL():Optimizer() {}
    ~OptimizerFTRL() override {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerFTRL;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_z = _z;
        pOpt->_n = _n;
        return pOpt;
    }

    string name() const override { return "FTRL"; }

    void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.1f;
        _z.resize(0, 0);
        _n.resize(0, 0);
    }

    void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        if (_n.size() == 0)
        {
            _z.setZero(dw.rows(), dw.cols());
            _n.setZero(dw.rows(), dw.cols());
        }
        MatrixFloat oldN = _n;
        _n += dw.cwiseAbs2();
        MatrixFloat sigma = (_n.cwiseSqrt() - oldN.cwiseSqrt()) / _fLearningRate;
        _z += dw - sigma.cwiseProduct(w);
        for (Index i = 0; i < w.size(); ++i)
        {
            float absZ = std::abs(_z(i));
            if (absZ <= 0.01f)
                w(i) = 0.f;
            else
                w(i) = -(_z(i) - std::copysign(0.01f, _z(i))) /
                    (_n(i) / _fLearningRate + 1.f);
        }
    }

private:
    MatrixFloat _z, _n;
};
//////////////////////////////////////////////////////////
//RPROP-  as in : https://pdfs.semanticscholar.org/df9c/6a3843d54a28138a596acc85a96367a064c2.pdf
// or in paper : Improving the Rprop Learning Algorithm (Christian Igel and Michael Husken)
class OptimizerRPROPm : public Optimizer
{
public:
    OptimizerRPROPm() :Optimizer()
    {}

    ~OptimizerRPROPm() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerRPROPm;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fDecay = _fDecay;
        pOpt->_fMomentum = _fMomentum;
        pOpt->_oldgradw = _oldgradw;
        pOpt->_mu = _mu;
        return pOpt;
    }

    string name() const override
    {
        return "RPROP-";
    }

    virtual void init() override
    {
        _oldgradw.resize(0,0);
        _mu.resize(0,0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init if needed
        if (_oldgradw.size() == 0)
        {
            _mu.resizeLike(dw);
            _mu.setConstant(0.0125f);
            _oldgradw=dw;
        }

        for(int i=0; i<_mu.size();i++)
        {
            float f=dw(i)*_oldgradw(i);
            float& mu=_mu(i);

            if(f<0.f)
            {
                mu*=0.5f;
                if (mu < 1.e-6f)
                    mu = 1.e-6f;
            }
            else if(f>0.f)
            {
                mu*=1.2f;
                if (mu > 50.f)
                    mu = 50.f;
            }

            if (dw(i) > 0.f)
                w(i) -= mu;
            else if (dw(i) < 0.f)
                w(i) += mu;
        }

        _oldgradw=dw;
    }
private:
    MatrixFloat _oldgradw,_mu;
};
//////////////////////////////////////////////////////////
//iRPROP-  as in : https://pdfs.semanticscholar.org/df9c/6a3843d54a28138a596acc85a96367a064c2.pdf
// or in paper : Improving the Rprop Learning Algorithm (Christian Igel and Michael Husken)
class OptimizeriRPROPm : public Optimizer
{
public:
    OptimizeriRPROPm() :Optimizer()
    {}

    ~OptimizeriRPROPm() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizeriRPROPm;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fDecay = _fDecay;
        pOpt->_fMomentum = _fMomentum;
        pOpt->_oldgradw = _oldgradw;
        pOpt->_mu = _mu;
        return pOpt;
    }

    string name() const override
    {
        return "iRPROP-";
    }

    virtual void init() override
    {
        _oldgradw.resize(0, 0);
        _mu.resize(0, 0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init if needed
        if (_oldgradw.size() == 0)
        {
            _mu.resizeLike(dw);
            _mu.setConstant(0.0125f);
            _oldgradw = dw;
        }

        for (int i = 0; i < _mu.size(); i++)
        {
            float dwi = dw(i);
            float f = dwi *_oldgradw(i);
            float& mu = _mu(i);

            if (f < 0.f)
            {
                mu *= 0.5f;
                if (mu < 1.e-6f)
                    mu = 1.e-6f;

                dwi = 0;
            }
            else if (f > 0.f)
            {
                mu *= 1.2f;
                if (mu > 50.f)
                    mu = 50.f;
            }

            if (dwi > 0.f)
                w(i) -= mu;
            else if (dwi < 0.f)
                w(i) += mu;

            _oldgradw(i) = dwi;
        }
    }
private:
    MatrixFloat _oldgradw, _mu;
};

//////////////////////////////////////////////////////////
// Muon optimizer
// Reference: "Muon: Family of Optimizers for General LLM Tasks"
class OptimizerMuon : public Optimizer
{
public:
    OptimizerMuon() :Optimizer()
    {
        _fMomentum = 0.95f;
    }

    ~OptimizerMuon() override
    {}

    Optimizer* clone() override
    {
        auto pOpt = new OptimizerMuon;
        pOpt->_fLearningRate = _fLearningRate;
        pOpt->_fMomentum = _fMomentum;
        return pOpt;
    }

    string name() const override
    {
        return "Muon";
    }

    virtual void init() override
    {
        if (_fLearningRate == -1.f) _fLearningRate = 0.02f;
        if (_fMomentum == -1.f) _fMomentum = 0.95f;

        _m.resize(0, 0);
    }

    virtual void optimize(MatrixFloat& w, const MatrixFloat& dw) override
    {
        assert(w.rows() == dw.rows());
        assert(w.cols() == dw.cols());

        // init _m if needed
        if (_m.size() == 0)
            _m.setZero(w.rows(), w.cols());

        // Muon update: accumulate momentum and apply sign-based updates
        // m = momentum * m + dw
        // w -= learning_rate * sign(m) * abs(dw)
        _m = _m * _fMomentum + dw;
        w -= _m.cwiseSign().cwiseProduct(dw.cwiseAbs()) * _fLearningRate;
    }
private:
    MatrixFloat _m;
};
//////////////////////////////////////////////////////////
Optimizer* create_optimizer(const string& sOptimizer)
{
    if (sOptimizer == "None")
        return new OptimizerNone;

    if (sOptimizer == "Adagrad")
        return new OptimizerAdagrad;

    if (sOptimizer == "Adadelta" || sOptimizer == "AdaDelta")
        return new OptimizerAdadelta;

    if (sOptimizer == "AdaBelief")
        return new OptimizerAdaBelief;

    if (sOptimizer == "AdaBound")
        return new OptimizerAdaBound;

    if (sOptimizer == "Adam")
        return new OptimizerAdam;

    if (sOptimizer == "AdamW")
        return new OptimizerAdamW;

    if (sOptimizer == "Amsgrad")
        return new OptimizerAmsgrad;

    if (sOptimizer == "Adamax")
        return new OptimizerAdamax;

    if (sOptimizer == "Momentum")
        return new OptimizerMomentum;

    if (sOptimizer == "MomentumNg")
        return new OptimizerMomentumNg;

    if (sOptimizer == "Muon")
        return new OptimizerMuon;

    if (sOptimizer == "Nesterov")
        return new OptimizerNesterov;

    if (sOptimizer == "Nadam")
        return new OptimizerNadam;

    if (sOptimizer == "RAdam")
        return new OptimizerRAdam;

    if (sOptimizer == "RMSProp")
        return new OptimizerRMSProp;

    if (sOptimizer == "LAMB")
        return new OptimizerLamb;

    if (sOptimizer == "Lion")
        return new OptimizerLion;

    if (sOptimizer == "Lookahead")
        return new OptimizerLookahead;

    if (sOptimizer == "Sophia")
        return new OptimizerSophia;

    if (sOptimizer == "FTRL")
        return new OptimizerFTRL;

    if (sOptimizer == "RPROP-")
        return new OptimizerRPROPm;

    if (sOptimizer == "iRPROP-")
        return new OptimizeriRPROPm;

    if (sOptimizer == "SGD")
        return new OptimizerSGD();

    if (sOptimizer == "Step")
        return new OptimizerStep();

    return nullptr;
}
//////////////////////////////////////////////////////////////////////////////
void list_optimizers_available(std::vector<std::string>& vsOptimizers)
{
    vsOptimizers.clear();

    vsOptimizers.push_back("None");
    vsOptimizers.push_back("Adagrad");
    vsOptimizers.push_back("Adadelta");
    vsOptimizers.push_back("AdaBelief");
    vsOptimizers.push_back("AdaBound");
    vsOptimizers.push_back("Adam");
    vsOptimizers.push_back("AdamW");
    vsOptimizers.push_back("Amsgrad");
    vsOptimizers.push_back("Nadam");
    vsOptimizers.push_back("RAdam");
    vsOptimizers.push_back("Adamax");
    vsOptimizers.push_back("LAMB");
    vsOptimizers.push_back("Lion");
    vsOptimizers.push_back("Lookahead");
    vsOptimizers.push_back("Sophia");
    vsOptimizers.push_back("FTRL");
    vsOptimizers.push_back("Momentum");
    vsOptimizers.push_back("MomentumNg");
    vsOptimizers.push_back("Muon");
    vsOptimizers.push_back("Nesterov");
    vsOptimizers.push_back("RMSProp");
    vsOptimizers.push_back("RPROP-");
    vsOptimizers.push_back("iRPROP-");
    vsOptimizers.push_back("SGD");
    vsOptimizers.push_back("Step");
}
//////////////////////////////////////////////////////////////////////////////
}

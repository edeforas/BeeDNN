/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include "Loss.h"

#include <cassert>
#include <cmath>

using namespace std;

namespace beednn {
////////////////////////////////////////////////////////////////
Loss::Loss()
{
    _bClassBalancing = false;
}
////////////////////////////////////////////////////////////////
Loss::~Loss()
{ }
//////////////////////////////////////////////////////////////////////////////
void Loss::set_class_balancing(const MatrixFloat& mWeight)
{
    _mWeightBalancing = mWeight;
    _bClassBalancing = _mWeightBalancing.size() != 0;
}
//////////////////////////////////////////////////////////////////////////////
void Loss::balance_with_weight(const MatrixFloat& mTruth, MatrixFloat& mGradient) const
{
    assert(_bClassBalancing);

    for (int i = 0; i < mGradient.rows(); i++)
    {
        assert(mTruth(i)>=0);
        assert(mTruth(i)<_mWeightBalancing.size());

        mGradient.row(i) *= _mWeightBalancing((int)mTruth(i));
    }
}
//////////////////////////////////////////////////////////////////////////////
void Loss::compute_gradient_penalty(const MatrixFloat&, float, MatrixFloat& mPenalty) const
{
	mPenalty.resize(1, 1);
	mPenalty.setZero();
}
//////////////////////////////////////////////////////////////////////////////
class LossMeanSquaredError : public Loss
{
public:
    string name() const override
    {
        return "MeanSquaredError";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mLoss= colWiseMean( (mPredicted - mTruth).cwiseAbs2() );

        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted,const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss = (mPredicted - mTruth)/ (float)mPredicted.cols();

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};

//////////////////////////////////////////////////////////////////////////////
//Huber Loss from https://en.wikipedia.org/wiki/Huber_loss
#define HUBER_SIGMA (1.f)
class LossHuber : public Loss
{
public:
    string name() const override
    {
        return "Huber";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        MatrixFloat m = (mPredicted - mTruth).cwiseAbs();

        for (Index i = 0; i < m.size(); i++)
        {
            if (m(i) < HUBER_SIGMA)
                m(i) = 0.5f*(m(i) * m(i));
            else
                m(i) = HUBER_SIGMA * m(i) - 0.5f*HUBER_SIGMA * HUBER_SIGMA;
        }

        mLoss= colWiseMean(m);
        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss = mPredicted- mTruth;
        for (Index i = 0; i < mGradientLoss.size(); i++)
        {
            if (mGradientLoss(i) > HUBER_SIGMA)
                mGradientLoss(i) = HUBER_SIGMA;
            else if (mGradientLoss(i) < -HUBER_SIGMA)
                mGradientLoss(i) = -HUBER_SIGMA;
        }

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};

//////////////////////////////////////////////////////////////////////////////
//PseudoHuber Loss from https://en.wikipedia.org/wiki/Huber_loss
#define PSEUDOHUBER_SIGMA (1.f)
#define PSEUDOHUBER_SIGMA_2 (PSEUDOHUBER_SIGMA*PSEUDOHUBER_SIGMA)
#define PSEUDOHUBER_INV_SIGMA_2 (1.f/PSEUDOHUBER_SIGMA_2)
class LossPseudoHuber : public Loss
{
public:
    string name() const override
    {
        return "PseudoHuber";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        MatrixFloat m = (mPredicted - mTruth).cwiseAbs2();

        for (Index i = 0; i < m.size(); i++)
            m(i) = PSEUDOHUBER_SIGMA_2 * (sqrtf(m(i)*PSEUDOHUBER_INV_SIGMA_2 + 1.f) - 1.f);

        mLoss = colWiseMean(m);
        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss = mPredicted - mTruth;

        for (Index i = 0; i < mGradientLoss.size(); i++)
        {
            float x = mGradientLoss(i);
            mGradientLoss(i) = x / sqrtf(x*x*PSEUDOHUBER_INV_SIGMA_2 + 1.f);
        }

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};
//////////////////////////////////////////////////////////////////////////////
class LossMeanCubicError : public Loss
{
public:
    string name() const override
    {
        return "MeanCubicError";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mLoss = colWiseMean((mPredicted - mTruth).array().cube().cwiseAbs());
        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss = mPredicted - mTruth;

        //todo vectorize
        for (Index i = 0; i < mGradientLoss.size(); i++)
        {
            float x = mGradientLoss(i);
            mGradientLoss(i) = 3.f*x*x*(x > 0.f ? 1.f : -1.f);
        }

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};
//////////////////////////////////////////////////////////////////////////////
class LossMeanAbsoluteError : public Loss
{
public:
    string name() const override
    {
        return "MeanAbsoluteError";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mLoss = colWiseMean((mPredicted - mTruth).cwiseAbs());
        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted,const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss=(mPredicted - mTruth).array().cwiseSign();

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};
//////////////////////////////////////////////////////////////////////////////
// same as MeanSquareError but do not divide by nbSamples
// see https://isaacchanghau.github.io/post/loss_functions/
class LossL2 : public Loss
{
public:
    string name() const override
    {
        return "L2";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mLoss = colWiseSum((mPredicted - mTruth).cwiseAbs2());
        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss = (mPredicted - mTruth);

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};
//////////////////////////////////////////////////////////////////////////////
// same as MeanAbsoluteError but do not divide by nbSamples
// see https://isaacchanghau.github.io/post/loss_functions/
class LossL1 : public Loss
{
public:
    string name() const override
    {
        return "L1";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mLoss = colWiseSum((mPredicted - mTruth).cwiseAbs());
        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss = (mPredicted - mTruth).cwiseSign() / (float)mPredicted.cols();

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};
//////////////////////////////////////////////////////////////////////////////
// same as MeanCubicError but do not divide by nbSamples
class LossL3 : public Loss
{
public:
    string name() const override
    {
        return "L3";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mLoss = colWiseSum((mPredicted - mTruth).array().cube().cwiseAbs());
        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss = mPredicted - mTruth;

        //todo vectorize
        for (Index i = 0; i < mGradientLoss.size(); i++)
        {
            float x = mGradientLoss(i);
            mGradientLoss(i) = 3.f*x*x*(x > 0.f ? 1.f:-1.f);
        }

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};
//////////////////////////////////////////////////////////////////////////////
class LossLogCosh : public Loss
{
public:
    string name() const override
    {
        return "LogCosh";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mLoss = colWiseMean((mPredicted - mTruth).array().cosh().log());
        if (_bClassBalancing)
            balance_with_weight(mTruth, mLoss);
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss = (mPredicted - mTruth).array().tanh();

        if (_bClassBalancing)
            balance_with_weight(mTruth, mGradientLoss);
    }
};
//////////////////////////////////////////////////////////////////////////////
// from https://gombru.github.io/2018/05/23/cross_entropy_loss
// and https://sefiks.com/2017/12/17/a-gentle-introduction-to-cross-entropy-loss-function/
// and https://www.tensorflow.org/api_docs/python/tf/keras/losses/CategoricalCrossentropy
// no class balancing
class LossCategoricalCrossEntropy : public Loss
{
public:
    string name() const override
    {
        return "CategoricalCrossEntropy"; //truth is one hot encoded
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        Index r = mPredicted.rows();
        Index c = mPredicted.cols();
        mLoss.resize(r, 1);

        for (Index j = 0; j < r; j++)
        {
            float fLoss = 0.f;
            for (int i = 0; i < c; i++)
            {
                float t = mTruth(j, i);
                float p = mPredicted(j, i);
                float lossTmp = -(t*logf(max(p, 1.e-8f)));
                fLoss += lossTmp;
            }
            mLoss(j, 0) = fLoss;
        }
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss.resize(mTruth.rows(), mTruth.cols());
        for (int i = 0; i < mTruth.size(); i++)
        {
            float p = mPredicted(i);
            float t = mTruth(i);
            mGradientLoss(i) = -(t / max(p, 1.e-8f))+ (1.f - t)/(max(1.f - p,1.e-8f));
        }
    }
};
//////////////////////////////////////////////////////////////////////////////
// and https://www.tensorflow.org/api_docs/python/tf/keras/losses/SparseCategoricalCrossentropy
// no class balancing
class LossSparseCategoricalCrossEntropy : public Loss
{
public:
    string name() const override
    {
        return "SparseCategoricalCrossEntropy"; //truth is index encoded
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == 1);
        assert(mTruth.rows() == mPredicted.rows());

        Index r = mPredicted.rows();
        mLoss.resize(r, 1);

        for (int i = 0; i< mPredicted.rows(); i++)
            mLoss(i) =-logf(max(mPredicted(i,(int)mTruth(i)), 1.e-8f)); //computing only when truth=1.
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    { //todo optimize all
        assert(mTruth.cols() == 1);
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss=mPredicted;

        for (int r = 0; r < mGradientLoss.rows(); r++)
        {
            int t = (int)mTruth(r);
            for (int c = 0; c < mGradientLoss.cols(); c++)
            {
                float p = mGradientLoss(r, c);
                if(t==c)
                    mGradientLoss(r,c) = -(1.f / max(p, 1.e-8f));
                else
                    mGradientLoss(r,c) = 1.f/(max(1.f - p, 1.e-8f));
            }
        }
    }
};
//////////////////////////////////////////////////////////////////////////////
// from https://math.stackexchange.com/questions/2503428/derivative-of-binary-cross-entropy-why-are-my-signs-not-right
// and https://ml-cheatsheet.readthedocs.io/en/latest/loss_functions.html
// no class balancing
class LossBinaryCrossEntropy : public Loss
{
public:
    string name() const override
    {
        return "BinaryCrossEntropy";
    }

    void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
    {
        assert(mTruth.cols() == 1);
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        Index  r= mPredicted.rows();
        mLoss.resize(r, 1);

        for (int i = 0; i < r; i++)
        {
            float p = mPredicted(i);
            float t = mTruth(i);
            mLoss(i)=-(t*logf(max(p, 1.e-8f)) + (1.f - t)*logf(max(1.f - p,1.e-8f )));
        }
    }

    void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
    {
        assert(mTruth.cols() == mPredicted.cols());
        assert(mTruth.rows() == mPredicted.rows());

        mGradientLoss.resize(mTruth.rows(), mTruth.cols());
        for (int i = 0; i < mTruth.size(); i++)
        {
            float p = mPredicted(i);
            float t = mTruth(i);
            mGradientLoss(i)= -(t / max(p,1.e-8f) - (1.f - t) / max((1.f - p),1.e-8f));
        }
    }
};
//////////////////////////////////////////////////////////////////////////////
// Generator objective -log(D(fake)). Discriminator objectives remain D(real) and D(fake)
// and use their binary targets through the standard BCE gradient.
class LossNonSaturatingBCE : public LossBinaryCrossEntropy
{
public:
	string name() const override
	{
		return "NonSaturatingBCE";
	}
};
//////////////////////////////////////////////////////////////////////////////
// Least Squares GAN objective. Real samples use target 1 and fake samples use target 0.
class LossLeastSquaresGAN : public Loss
{
public:
	string name() const override
	{
		return "LeastSquaresGAN";
	}

	void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
	{
		assert(mTruth.cols() == 1);
		assert(mTruth.cols() == mPredicted.cols());
		assert(mTruth.rows() == mPredicted.rows());

		mLoss.resize(mPredicted.rows(), 1);
		for (Index i = 0; i < mPredicted.rows(); i++)
		{
			const float difference = mPredicted(i) - mTruth(i);
			mLoss(i) = difference * difference;
		}
	}

	void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
	{
		assert(mTruth.cols() == mPredicted.cols());
		assert(mTruth.rows() == mPredicted.rows());

		mGradientLoss = (mPredicted - mTruth) * 2.f;
	}
};
//////////////////////////////////////////////////////////////////////////////
// Wasserstein GAN objective. Real target = 1, fake target = 0.
class LossWassersteinGAN : public Loss
{
public:
	string name() const override
	{
		return "WassersteinGAN";
	}

	void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
	{
		assert(mTruth.cols() == 1);
		assert(mTruth.cols() == mPredicted.cols());
		assert(mTruth.rows() == mPredicted.rows());

		mLoss.resize(mPredicted.rows(), 1);
		for (Index i = 0; i < mPredicted.rows(); i++)
			mLoss(i) = mPredicted(i) * (1.f - 2.f * mTruth(i));
	}

	void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
	{
		assert(mTruth.cols() == mPredicted.cols());
		assert(mTruth.rows() == mPredicted.rows());

		mGradientLoss.resize(mTruth.rows(), mTruth.cols());
		for (Index i = 0; i < mTruth.size(); i++)
			mGradientLoss(i) = 1.f - 2.f * mTruth(i);
	}
};
//////////////////////////////////////////////////////////////////////////////
// Wasserstein GAN with gradient penalty:
// add lambda * (||dD/dx||_2 - 1)^2 for an interpolated mixed sample.
class LossWassersteinGANGradientPenalty : public LossWassersteinGAN
{
public:
	string name() const override
	{
		return "WGANGP";
	}

	void compute_gradient_penalty(const MatrixFloat& mGradientInput, float fWeight, MatrixFloat& mPenalty) const override
	{
		assert(mGradientInput.rows() > 0);

		float sumPenalty = 0.f;
		for (Index sample = 0; sample < mGradientInput.rows(); sample++)
		{
			const float norm = mGradientInput.row(sample).norm();
			const float difference = norm - 1.f;
			sumPenalty += difference * difference;
		}

		mPenalty.resize(1, 1);
		mPenalty(0) = fWeight * sumPenalty / (float)mGradientInput.rows();
	}
};
//////////////////////////////////////////////////////////////////////////////
// R1 regularization: gamma / 2 * ||dD/dx(real)||_2^2.
class LossR1Regularization : public Loss
{
public:
	string name() const override
	{
		return "R1Regularization";
	}

	void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
	{
		(void)mPredicted;
		(void)mTruth;
		mLoss.resize(1, 1);
		mLoss.setZero();
	}

	void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
	{
		mGradientLoss.resize(mPredicted.rows(), mPredicted.cols());
		mGradientLoss.setZero();
		(void)mTruth;
	}

	void compute_gradient_penalty(const MatrixFloat& mGradientInput, float fWeight, MatrixFloat& mPenalty) const override
	{
		assert(mGradientInput.rows() > 0);

		float sumPenalty = 0.f;
		for (Index sample = 0; sample < mGradientInput.rows(); sample++)
			sumPenalty += mGradientInput.row(sample).squaredNorm();

		mPenalty.resize(1, 1);
		mPenalty(0) = fWeight * sumPenalty / (float)mGradientInput.rows();
	}
};
//////////////////////////////////////////////////////////////////////////////
// Hinge GAN objective. Real target = 1, fake target = 0.
class LossHingeGAN : public Loss
{
public:
	string name() const override
	{
		return "HingeGAN";
	}

	void compute(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mLoss) const override
	{
		assert(mTruth.cols() == 1);
		assert(mTruth.cols() == mPredicted.cols());
		assert(mTruth.rows() == mPredicted.rows());

		mLoss.resize(mPredicted.rows(), 1);
		for (Index i = 0; i < mPredicted.rows(); i++)
		{
			if (mTruth(i) > 0.5f)
				mLoss(i) = max(0.f, 1.f - mPredicted(i));
			else
				mLoss(i) = max(0.f, 1.f + mPredicted(i));
		}
	}

	void compute_gradient(const MatrixFloat& mPredicted, const MatrixFloat& mTruth, MatrixFloat& mGradientLoss) const override
	{
		assert(mTruth.cols() == mPredicted.cols());
		assert(mTruth.rows() == mPredicted.rows());

		mGradientLoss.resize(mTruth.rows(), mTruth.cols());
		for (Index i = 0; i < mTruth.size(); i++)
		{
			if (mTruth(i) > 0.5f)
				mGradientLoss(i) = mPredicted(i) < 1.f ? -1.f : 0.f;
			else
				mGradientLoss(i) = mPredicted(i) > -1.f ? 1.f : 0.f;
		}
	}
};
//////////////////////////////////////////////////////////////////////////////
Loss* create_loss(const string& sLoss)
{
    if(sLoss =="MeanSquaredError")
        return new LossMeanSquaredError;

    if(sLoss =="MeanAbsoluteError")
        return new LossMeanAbsoluteError;

    if (sLoss == "MeanCubicError")
        return new LossMeanCubicError;

    if(sLoss == "L2")
        return new LossL2;

    if(sLoss == "L1")
        return new LossL1;

    if (sLoss == "L3")
        return new LossL3;

    if(sLoss == "LogCosh")
        return new LossLogCosh;

    if (sLoss == "Huber")
        return new LossHuber;

    if (sLoss == "PseudoHuber")
        return new LossPseudoHuber;

    if(sLoss =="CategoricalCrossEntropy")
        return new LossCategoricalCrossEntropy;

    if(sLoss =="SparseCategoricalCrossEntropy")
        return new LossSparseCategoricalCrossEntropy;

    if(sLoss == "BinaryCrossEntropy")
        return new LossBinaryCrossEntropy;

    if(sLoss == "NonSaturatingBCE")
        return new LossNonSaturatingBCE;

    if(sLoss == "LeastSquaresGAN")
        return new LossLeastSquaresGAN;

    if(sLoss == "WassersteinGAN")
        return new LossWassersteinGAN;

    if(sLoss == "WGANGP")
        return new LossWassersteinGANGradientPenalty;

    if(sLoss == "HingeGAN")
        return new LossHingeGAN;

    if(sLoss == "R1Regularization")
        return new LossR1Regularization;

    return nullptr;
}
//////////////////////////////////////////////////////////////////////////////
void list_loss_available(std::vector<std::string>& vsLoss)
{
    vsLoss.clear();

    vsLoss.push_back("MeanSquaredError");
    vsLoss.push_back("MeanAbsoluteError");
    vsLoss.push_back("MeanCubicError");
    vsLoss.push_back("L2");
    vsLoss.push_back("L1");
    vsLoss.push_back("L3");
    vsLoss.push_back("Huber");
    vsLoss.push_back("PseudoHuber");
    vsLoss.push_back("LogCosh");
    vsLoss.push_back("CategoricalCrossEntropy");
    vsLoss.push_back("SparseCategoricalCrossEntropy");
    vsLoss.push_back("BinaryCrossEntropy");
    vsLoss.push_back("NonSaturatingBCE");
    vsLoss.push_back("LeastSquaresGAN");
    vsLoss.push_back("WassersteinGAN");
    vsLoss.push_back("WGANGP");
    vsLoss.push_back("HingeGAN");
    vsLoss.push_back("R1Regularization");
}
//////////////////////////////////////////////////////////////////////////////
}
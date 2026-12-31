#pragma once

#include "Framework/Module.h"
#include "PerceptorDiagnostics.h"
#include "PerceptorOutput.h"

#include "Representations/Infrastructure/CameraImage.h"
#include "Representations/Infrastructure/CameraInfo.h"
#include "Representations/Perception/ImagePreprocessing/CameraMatrix.h"

#include "Representations/Perception/BallPercepts/BallPercept.h"
#include "Representations/Perception/ImagePreprocessing/BodyContour.h"
#include "Representations/Perception/ObstaclePercepts/RobotPercept.h"

#include "Representations/Configuration/BallSpecification.h"
#include "Representations/Configuration/RobotDimensions.h"
#include "Representations/Perception/ImagePreprocessing/FieldBoundary.h"
#include "Representations/Perception/MeasurementCovariance.h"
#include "Representations/Perception/ObstaclePercepts/JerseyClassifier.h"

#include <CompiledNN2ONNX/CompiledNN.h>
#include <CompiledNN2ONNX/Model.h>

#include <memory>
#include <optional>
#include <vector>

MODULE(RobotBallPerceptor,
{,
  REQUIRES(BallSpecification),
  REQUIRES(BodyContour),
  REQUIRES(CameraImage),
  REQUIRES(CameraInfo),
  REQUIRES(CameraMatrix),
  REQUIRES(FieldBoundary),
  REQUIRES(JerseyClassifier),
  REQUIRES(MeasurementCovariance),
  REQUIRES(RobotDimensions),

  PROVIDES(BallPercept),
  PROVIDES(RobotPercept),
  DEFINES_PARAMETERS(
  {,
    (float)(3.f) minObstacleToBallRatio, /**< The obstacle area of an obstacle should be three times bigger than the ball */
    (int)(10) numOfBodyContourSamples, /**< Number of samples taken when checking if a detected robot is this robot itself */
    (float)(0.5f) minRatioAboveBodyContour,
    (float)(0.45f) boxConfidenceThreshold, /**< Minimum confidence of a bounding box to be used */
    (float)(0.5f) iouThreshold, /**< If the IOU of two boxes is lower, the two boxes probably point to separate objects */
    (float)(0.5f) ballPixelRadiusFactor, /**< Ball radius times this factor is used to check, if the detected ball is too big or small in the image. */
    (float)(2.f) ballPixelRadiusBaseOffset, /**< Base offset added to check, whether the ball is too big or small in the image. */
  }),
});

class RobotBallPerceptor : public RobotBallPerceptorBase
{
private:
  using Prediction = PerceptorOutput::Prediction;
  using ObjectType = PerceptorOutput::ObjectType;

  /**
   * Used to load and compile the model
   */
  std::unique_ptr<NeuralNetworkONNX::Model> model;
  NeuralNetworkONNX::CompiledNN compiled;

  const PerceptorInput layout;
  bool modelReady = false;
  std::optional<PerceptorDiagnostics> diagnostics;

  /** Predictions that are good, i.e have not been filtered out */
  std::vector<Prediction> usefulPredicts;

  /** Both representations share the last successfully processed exposure. */
  std::optional<unsigned> lastProcessedTimestamp;

  /** Cached percepts, which are populated at once */
  BallPercept cachedBallPercept;
  RobotPercept cachedRobotPercept;

  /**
   * This method is called when the representation provided needs to be updated.
   * @param theBallPercept The representation updated.
   */
  void update(BallPercept& theBallPercept);

  /**
   * This method is called when the representation provided needs to be updated.
   * @param theRobotPercept The representation updated.
   */
  void update(RobotPercept& theRobotPercept);

  /**
   * Filter out unrealistic obstacles (too small and in own body).
   */
  void filterPredictions();

  /**
   * Processes the entire frame at most once per time stamp
   */
  bool processFrameOnce();

  /**
   * Populates the given Representation. It does what update() would usually do.
   *
   * @param theBallPercept the ball representation to populate
   */
  void writeBallPercept(BallPercept& theBallPercept);

  /**
   * Populates the given Representation. It does what update() would usually do.
   *
   * @param theRobotPercept the ball representation to populate
   */
  void writeRobotPercept(RobotPercept& theRobotPercept);

public:
  RobotBallPerceptor();
};

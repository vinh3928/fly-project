using System;
using UnityEngine;

namespace FlySimulation.Experiments
{
    /// <summary>
    /// Serializable experiment-controlled environment and episode parameters.
    /// </summary>
    [Serializable]
    public sealed class ExperimentConfiguration
    {
        [Header("Identity")]
        public string ExperimentId = "experiment_000001";
        public string FlyId = "fly_001";
        public int RandomSeed = 42;

        [Header("Timing")]
        [Tooltip("Episode wall-clock limit in seconds. <= 0 disables the timer (live continuous).")]
        public float EpisodeDurationSeconds = 0f;
        public float PhysicsHz = 200f;
        public float DecisionHz = 20f;
        public float VisionHz = 30f;
        public float RecordingHz = 50f;

        [Header("Chamber")]
        // 5× the prior 0.1×0.05×0.1 m arena (still compact vs original 1×0.5×1 m).
        public Vector3 ChamberSize = new Vector3(0.5f, 0.25f, 0.5f);
        public float LightIntensity = 1f;
        public float TemperatureCelsius = 25f;
        public float Humidity = 0.5f;
        public Vector3 WindDirection = Vector3.forward;
        public float WindStrength = 0f;

        [Header("Exit tunnel (+Z wall) and outside world")]
        public bool TunnelEnabled = true;
        // Passage depth beyond the wall's outer face (meters).
        public float TunnelLength = 0.08f;
        // Opening width as a fraction of ChamberSize.x.
        public float TunnelWidthFraction = 0.5f;
        // Opening runs from the floor up to the chamber ceiling; TunnelHeight applies when false.
        public bool TunnelFullHeight = true;
        public float TunnelHeight = 0.06f;

        [Header("Chemistry")]
        public const float SourcePuddleDiameter = 0.012f;
        // Hard plume radius (meters). Zero smell beyond this distance from puddle center.
        public const float DefaultChemicalSpread = 0.100f;
        // Sugar plume: 1.0 at the puddle center, falling to 0.01 at a 1 m rim.
        public const float SugarPlumeRadius = 1.0f;
        public const float SugarPlumeEdgeFraction = 0.01f;

        public Vector3 SugarSourcePosition = new Vector3(0.15f, 0.01f, 0.15f);
        public Vector3 BitterSourcePosition = new Vector3(-0.15f, 0.01f, -0.15f);
        public float SugarStrength = 1f;
        public float BitterStrength = 1f;
        public float ChemicalSpread = DefaultChemicalSpread;
        public float ResolvedChemicalSpread => Mathf.Max(DefaultChemicalSpread, ChemicalSpread);

        [Header("Obstacles")]
        public Vector3[] ObstaclePositions = Array.Empty<Vector3>();

        [Header("Fly spawn")]
        // BodyScale 1. Center of chamber in XZ; Y refined so feet rest on the floor.
        public Vector3 FlySpawnPosition = new Vector3(0f, 0.04f, 0f);
        public Vector3 FlySpawnEuler = Vector3.zero;
        public float BodyScale = 1f;

        [Header("Locomotion")]
        [Tooltip("Phase 2: unlock rotation and enable balance + walking forces.")]
        public bool LocomotionEnabled = true;

        [Header("Homeostasis")]
        public float InitialEnergy = 1f;
        public float InitialHydration = 1f;
        // Energy burn disabled for open-ended play / flight teaching (tests set rates explicitly).
        public float MetabolismRate = 0f;
        public float MovementEnergyCost = 0f;
        public float WingEnergyCost = 0f;

        [Header("Rewards")]
        public float CuriosityWeight = 0.1f;
        public float EnergyWeight = 1f;
        public float HydrationWeight = 1f;
        public float DamageWeight = 2f;
        public float EffortWeight = 0.05f;
        public float InstabilityWeight = 0.5f;

        public void ApplySeed()
        {
            UnityEngine.Random.InitState(RandomSeed);
        }

        public static ExperimentConfiguration Default()
        {
            return new ExperimentConfiguration();
        }

        public string ToJson(bool pretty = true)
        {
            return JsonUtility.ToJson(this, pretty);
        }

        public static ExperimentConfiguration FromJson(string json)
        {
            return JsonUtility.FromJson<ExperimentConfiguration>(json);
        }
    }
}

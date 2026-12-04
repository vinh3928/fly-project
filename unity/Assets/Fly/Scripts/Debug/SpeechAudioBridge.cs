using FlySimulation.Fly.Motors;
using FlySimulation.Fly.Sensors;
using UnityEngine;

namespace FlySimulation.Fly.DebugViz
{
    /// <summary>
    /// Binds ears + mouth to the speech SideChannel.
    /// Ear features are throttled — not every 200 Hz FixedUpdate.
    /// </summary>
    [DisallowMultipleComponent]
    public sealed class SpeechAudioBridge : MonoBehaviour
    {
        // Match ~20 Hz decisions when FixedUpdate is 200 Hz (period 10).
        public const int DefaultSendEveryFixed = 10;

        [SerializeField] private FlyAudioCapture ears;
        [SerializeField] private FlyMouthActuator mouth;
        [SerializeField] private int sendEveryFixed = DefaultSendEveryFixed;

        private int _fixedTicks;

#if UNITY_MLAGENTS
        private SpeechDebugChannel _channel;
#endif

        private void Awake()
        {
            if (ears == null)
            {
                ears = GetComponentInChildren<FlyAudioCapture>(true);
            }

            if (mouth == null)
            {
                mouth = GetComponentInChildren<FlyMouthActuator>(true);
            }
        }

        private void OnEnable()
        {
#if UNITY_MLAGENTS
            if (ears != null && mouth != null)
            {
                _channel = SpeechDebugChannel.Register(ears, mouth);
            }
#endif
        }

        private void OnDisable()
        {
#if UNITY_MLAGENTS
            if (_channel != null)
            {
                _channel.Unregister();
                _channel = null;
            }
#endif
        }

        private void FixedUpdate()
        {
#if UNITY_MLAGENTS
            _fixedTicks++;
            int every = Mathf.Max(1, sendEveryFixed);
            if (_fixedTicks % every != 0)
            {
                return;
            }

            _channel?.SendAudioFeatures();
#endif
        }

        /// <summary>EditMode: apply mouth without SideChannel.</summary>
        public void ApplyMouthForTests(float[] ctrl)
        {
            if (mouth == null)
            {
                mouth = GetComponentInChildren<FlyMouthActuator>(true);
            }

            if (mouth != null)
            {
                mouth.SetArticulatory(ctrl);
            }
        }

        public FlyAudioCapture Ears => ears;
        public FlyMouthActuator Mouth => mouth;
    }
}

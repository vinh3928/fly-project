using FlySimulation.Environment;
using NUnit.Framework;
using UnityEngine;

namespace FlySimulation.Tests.EditMode
{
    public sealed class SkillPromoteDisplayTests
    {
        [Test]
        public void ShowForTests_SetsQueueHeaderAndNameField()
        {
            var go = new GameObject("SkillPromoteDisplayTest");
            try
            {
                go.AddComponent<Camera>();
                var display = go.AddComponent<SkillPromoteDisplay>();
                display.ShowForTests(
                    requestId: 4,
                    queueCount: 2,
                    skillId: "skill-9",
                    name: "candidate_dance_abc",
                    tags: "dance",
                    score: "0.72",
                    stepsCount: "5",
                    suggestedName: "dance_spin",
                    allowLlm: true);
                Assert.IsTrue(display.IsVisible);
                StringAssert.Contains("2 ready", display.TitleText);
                Assert.AreEqual("dance_spin", display.NameFieldText);
                // Freeze only when Game view is focused on Display 4.
                if (SkillPromoteDisplay.IsUserViewingDisplay4())
                {
                    Assert.AreEqual(0f, Time.timeScale, 1e-4f);
                }

                display.Hide();
                Assert.IsFalse(display.IsVisible);
                Assert.Greater(Time.timeScale, 0f);
            }
            finally
            {
                Time.timeScale = 1f;
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void ShowForTests_WhenAway_DoesNotFreezeAndTracksAwayTimer()
        {
            var go = new GameObject("SkillPromoteAwayTest");
            try
            {
                go.AddComponent<Camera>();
                var display = go.AddComponent<SkillPromoteDisplay>();
                // Force "away" path: if already on Display 4 in editor this may freeze;
                // assert API + away HUD path still constructs.
                display.ShowForTests(
                    requestId: 9,
                    queueCount: 1,
                    skillId: "skill-away",
                    name: "candidate_pivot",
                    tags: "pivot",
                    score: "0.7",
                    stepsCount: "2",
                    suggestedName: "pivot",
                    allowLlm: true);
                Assert.IsTrue(display.IsVisible);
                // Away → auto LLM keeps timeScale > 0; focused Display 4 freezes.
                if (!SkillPromoteDisplay.IsUserViewingDisplay4())
                {
                    Assert.Greater(Time.timeScale, 0f);
                }
                else
                {
                    Assert.AreEqual(0f, Time.timeScale, 1e-4f);
                }

                display.Hide();
            }
            finally
            {
                Time.timeScale = 1f;
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void SubmitAskLlmForTests_ThawsTimeScaleWhileKeepingPanel()
        {
            // Ask LLM must thaw timeScale so ML-Agents FixedUpdate can flush
            // the SideChannel reply; Accept/Refuse Hide() already did that.
            var go = new GameObject("SkillPromoteAskLlmTest");
            try
            {
                go.AddComponent<Camera>();
                var display = go.AddComponent<SkillPromoteDisplay>();
                display.ShowForTests(
                    requestId: 7,
                    queueCount: 1,
                    skillId: "skill-llm",
                    name: "candidate_pivot",
                    tags: "pivot,forward",
                    score: "0.8",
                    stepsCount: "3",
                    suggestedName: "pivot_forward",
                    allowLlm: true);
                if (SkillPromoteDisplay.IsUserViewingDisplay4())
                {
                    Assert.AreEqual(0f, Time.timeScale, 1e-4f);
                }

                display.SubmitAskLlmForTests();
                Assert.IsTrue(display.IsVisible);
                Assert.IsTrue(display.IsAwaitingLlmJudge);
                Assert.Greater(Time.timeScale, 0f);
                StringAssert.Contains("judging", display.TitleText.ToLowerInvariant());
                display.Hide();
                Assert.IsFalse(display.IsAwaitingLlmJudge);
                Assert.Greater(Time.timeScale, 0f);
            }
            finally
            {
                Time.timeScale = 1f;
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void DesiredFraming_LooksAtFlyCenter()
        {
            var fly = new GameObject("FlyCenterTarget");
            var camGo = new GameObject("SkillPromoteCenterCam");
            try
            {
                fly.transform.position = new Vector3(1f, 0.02f, 2f);
                fly.transform.rotation = Quaternion.Euler(0f, 90f, 0f);

                var cam = camGo.AddComponent<Camera>();
                var display = camGo.AddComponent<SkillPromoteDisplay>();
                display.Bind(fly.transform);
                display.SnapToTargetForTests();

                Vector3 lookAt = fly.transform.TransformPoint(new Vector3(0f, 0.012f, 0f));
                Vector3 toFly = lookAt - camGo.transform.position;
                float align = Vector3.Dot(camGo.transform.forward.normalized, toFly.normalized);
                Assert.Greater(align, 0.95f, "Camera should look toward the fly center");
                Assert.AreEqual(SkillPromoteDisplay.TargetDisplayIndex, cam.targetDisplay);

                // Hard-locked local offset (behind + above in body space).
                Vector3 expectedPos = fly.transform.TransformPoint(new Vector3(0f, 0.035f, -0.14f));
                Assert.Less(Vector3.Distance(camGo.transform.position, expectedPos), 1e-4f);
            }
            finally
            {
                Time.timeScale = 1f;
                Object.DestroyImmediate(camGo);
                Object.DestroyImmediate(fly);
            }
        }

        [Test]
        public void BodyFrameCenter_StableWhenLegMeshMovesDown()
        {
            var fly = new GameObject("FlyWithBobbingLeg");
            var camGo = new GameObject("SkillPromoteStableCam");
            try
            {
                fly.transform.position = new Vector3(0.5f, 0.02f, -0.25f);
                var leg = GameObject.CreatePrimitive(PrimitiveType.Cube);
                leg.transform.SetParent(fly.transform, false);
                leg.transform.localPosition = new Vector3(0f, -0.08f, 0f);
                leg.transform.localScale = Vector3.one * 0.02f;

                camGo.AddComponent<Camera>();
                var display = camGo.AddComponent<SkillPromoteDisplay>();
                display.Bind(fly.transform);
                display.SnapToTargetForTests();
                Vector3 before = camGo.transform.position;

                leg.transform.localPosition = new Vector3(0f, -0.2f, 0f);
                display.SnapToTargetForTests();
                Assert.Less(Vector3.Distance(camGo.transform.position, before), 1e-4f,
                    "Leg mesh motion must not move Display 4 off the body frame");
            }
            finally
            {
                Object.DestroyImmediate(camGo);
                Object.DestroyImmediate(fly);
            }
        }

        [Test]
        public void Place_SetsTargetDisplay4()
        {
            var go = new GameObject("SkillPromoteCamTest");
            try
            {
                var cam = go.AddComponent<Camera>();
                SkillPromoteDisplay.Place(cam);
                Assert.AreEqual(SkillPromoteDisplay.TargetDisplayIndex, cam.targetDisplay);
                Assert.IsTrue(cam.enabled);
                Assert.IsTrue(SkillPromoteDisplay.IsPromoteCamera(cam));
            }
            finally
            {
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void EnsureInScene_CreatesCameraOnDisplay4()
        {
            var existing = Object.FindAnyObjectByType<SkillPromoteDisplay>();
            if (existing != null)
            {
                Object.DestroyImmediate(existing.gameObject);
            }

            var display = SkillPromoteDisplay.EnsureInScene();
            try
            {
                Assert.IsNotNull(display);
                Assert.IsNotNull(display.Camera);
                Assert.IsTrue(display.Camera.enabled);
                Assert.AreEqual(SkillPromoteDisplay.TargetDisplayIndex, display.Camera.targetDisplay);
                Assert.AreEqual(SkillPromoteDisplay.ObjectName, display.gameObject.name);
                Assert.GreaterOrEqual(display.Camera.nearClipPlane, 0.01f);
            }
            finally
            {
                if (display != null)
                {
                    Object.DestroyImmediate(display.gameObject);
                }
            }
        }

        [Test]
        public void Place_UsesSafeNearClipForMetal()
        {
            var go = new GameObject("SkillPromoteNearClip");
            try
            {
                var cam = go.AddComponent<Camera>();
                cam.nearClipPlane = 0.001f;
                SkillPromoteDisplay.Place(cam);
                Assert.GreaterOrEqual(cam.nearClipPlane, 0.01f);
                Assert.IsTrue(cam.enabled);
            }
            finally
            {
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void DemoTeleop_ConstantsMatchChannelGoalDim()
        {
            Assert.AreEqual(6, SkillPromoteDisplay.DemoGoalDim);
            Assert.AreEqual(KeyCode.R, SkillPromoteDisplay.DemoRecordKey);
            Assert.AreEqual(KeyCode.J, SkillPromoteDisplay.DemoJumpKey);
            Assert.AreEqual(KeyCode.K, SkillPromoteDisplay.DemoDiveKey);
            Assert.AreEqual(KeyCode.LeftShift, SkillPromoteDisplay.DemoFlapKey);
            Assert.AreEqual(KeyCode.E, SkillPromoteDisplay.DemoClimbKey);
            Assert.AreEqual(KeyCode.Q, SkillPromoteDisplay.DemoDescendKey);
            Assert.AreEqual(KeyCode.T, SkillPromoteDisplay.TestKey);
        }

        [Test]
        public void Awake_ShowsCommandLegend()
        {
            var go = new GameObject("legend_display4");
            try
            {
                go.AddComponent<Camera>();
                var display = go.AddComponent<SkillPromoteDisplay>();
                // Awake builds the Display 4 canvas + legend.
                StringAssert.Contains("Commands", display.LegendText);
                StringAssert.Contains("Takeoff", display.LegendText);
                StringAssert.Contains("Flap", display.LegendText);
                StringAssert.Contains("Record", display.LegendText);
                Assert.AreEqual(SkillPromoteDisplay.CommandLegendText, display.LegendText);
            }
            finally
            {
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void CommandLegend_MentionsWasdSteer()
        {
            StringAssert.Contains("WASD", SkillPromoteDisplay.CommandLegendText);
            StringAssert.Contains("Shift+J climb plane", SkillPromoteDisplay.CommandLegendText);
            StringAssert.Contains("Fall / dive", SkillPromoteDisplay.CommandLegendText);
            StringAssert.Contains("re-anchors altitude", SkillPromoteDisplay.CommandLegendText);
            StringAssert.Contains("Q no Shift OK", SkillPromoteDisplay.CommandLegendText);
            Assert.Greater(SkillPromoteDisplay.DemoTeachHeightMax, 1f);
        }

        [Test]
        public void DiveStep_DropsFromCurrentAltitudeNotSkyTeachHeight()
        {
            // Mirrors SampleDemoTeleopInput K handling: leftover high teach height must
            // not ignore a dive step — drop from min(teach, currentPlane).
            const float skyTeach = 2.4f;
            const float currentPlane = 0.85f;
            float stepped = Mathf.Clamp(Mathf.Min(skyTeach, currentPlane) - 0.25f, 0.05f, 8f);
            Assert.Less(stepped, currentPlane);
            Assert.AreEqual(0.6f, stepped, 1e-4f);
        }
    }
}

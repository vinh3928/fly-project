using FlySimulation.Fly.Motors;
using NUnit.Framework;
using UnityEngine;

namespace FlySimulation.Tests.EditMode
{
    public sealed class Phase10FlightTests
    {
        [Test]
        public void Jump_WithoutFlap_IsAboutOneCm_ThenLands()
        {
            using var fx = new LocomotionFixture();
            float standY = fx.Fly.transform.position.y;
            float dt = 0.02f;

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.5f, 0.45f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            float maxY = fx.Fly.transform.position.y;
            for (int i = 0; i < 90; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.5f, 0.45f);
                fx.Motors.SetJump(0f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
                maxY = Mathf.Max(maxY, fx.Fly.transform.position.y);
                if (!fx.Motors.IsAirborne)
                {
                    break;
                }
            }

            Assert.LessOrEqual(maxY - standY, 0.025f, "J without Shift must not rocket");
            Assert.IsFalse(fx.Motors.IsAirborne, "hop without flap should land");
        }

        [Test]
        public void Jump_WithWalkFlap_DoesNotKeepClimbing()
        {
            // Mind walk goals are h0.5 + high f — must not plane-seek up every tick after J.
            using var fx = new LocomotionFixture();
            float standY = fx.Fly.transform.position.y;
            float dt = 0.02f;

            fx.Motors.SetHighLevelCommands(0.8f, 0f, 0.5f, 0.85f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            float maxY = fx.Fly.transform.position.y;
            fx.Motors.SetJump(0f);
            for (int i = 0; i < 90; i++)
            {
                fx.Motors.SetHighLevelCommands(0.8f, 0f, 0.5f, 0.85f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
                maxY = Mathf.Max(maxY, fx.Fly.transform.position.y);
                if (!fx.Motors.IsAirborne)
                {
                    break;
                }
            }

            Assert.LessOrEqual(maxY - standY, 0.04f, "walk flap after jump must not keep lifting");
            Assert.IsFalse(fx.Motors.IsAirborne, "hop with walk flap should land");
        }

        [Test]
        public void Airborne_StaleElevatedTargetHeight_DoesNotLiftWithoutFlap()
        {
            // Balance used to snap Y toward a remembered perch. Upright torque
            // must leave altitude alone; zero flap falls.
            using var fx = new LocomotionFixture();
            float groundY = fx.Fly.transform.position.y;
            float dt = 0.02f;

            Vector3 p = fx.Fly.transform.position;
            p.y = groundY + 0.1f;
            fx.Body.RootBody.position = p;
            Physics.SyncTransforms();

            fx.Motors.SetHighLevelCommands(0f, 0f, 1f, 0f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            fx.Motors.SetJump(0f);
            float startY = fx.Fly.transform.position.y;
            float maxY = startY;
            for (int i = 0; i < 60; i++)
            {
                fx.Body.FixedSensorUpdate();
                fx.Motors.SetHighLevelCommands(0f, 0f, 1f, 0f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
                maxY = Mathf.Max(maxY, fx.Fly.transform.position.y);
            }

            Assert.LessOrEqual(maxY, startY + 0.02f, "balance must not climb toward stale TargetHeight");
            Assert.Less(fx.Fly.transform.position.y, startY, "zero flap must fall under gravity");
        }

        [Test]
        public void Jump_TakeoffThenHover_ThenLand()
        {
            using var fx = new LocomotionFixture();
            float standY = fx.Fly.transform.position.y;
            float dt = 0.02f;

            // Takeoff pulse alone (~1 cm); do not flap yet.
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.5f, 0.2f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne, "jump should leave the ground");
            Assert.LessOrEqual(
                fx.Fly.transform.position.y - standY,
                0.02f,
                "single jump press should be ~1 cm, not a rocket");

            // Sustain hover with high flap + mid/high height.
            fx.Motors.SetJump(0f);
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.65f, 0.9f);
            float maxY = fx.Fly.transform.position.y;
            for (int i = 0; i < 90; i++)
            {
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
                maxY = Mathf.Max(maxY, fx.Fly.transform.position.y);
            }

            Assert.IsTrue(fx.Motors.IsAirborne, "strong flap should sustain flight");
            Assert.Greater(maxY, standY + 0.01f, "should climb above stand height");

            // Cut lift → land.
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.4f, 0.2f);
            for (int i = 0; i < 180; i++)
            {
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
                if (!fx.Motors.IsAirborne)
                {
                    break;
                }
            }

            Assert.IsFalse(fx.Motors.IsAirborne, "low flap should land");
            Assert.Less(fx.Fly.transform.position.y, standY, "lands on the rigid floor, not the old perch");
            Assert.Greater(fx.Fly.transform.position.y, 0f);
        }

        [Test]
        public void HeightCommandForCurrentAltitude_MatchesPresentHeight()
        {
            using var fx = new LocomotionFixture();
            float standY = fx.Fly.transform.position.y;
            Vector3 p = fx.Fly.transform.position;
            p.y = standY + 0.1f;
            fx.Body.RootBody.position = p;
            Physics.SyncTransforms();

            float height = fx.Motors.HeightCommandForCurrentAltitude();
            // ~0.1 m above stand ≈ planeT ~0.4 → height ~0.7
            Assert.Greater(height, 0.55f);
            Assert.Less(height, 1.2f);

            fx.Motors.SetHighLevelCommands(0f, 0f, height, 0.9f);
            Assert.AreEqual(height, fx.Motors.HeightCommand, 1e-4f);
        }

        [Test]
        public void Airborne_DivePulse_LowersAltitude()
        {
            using var fx = new LocomotionFixture();
            float dt = 0.02f;

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.9f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            fx.Motors.SetJump(0f);
            for (int i = 0; i < 40; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.9f, 0.9f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            float highY = fx.Fly.transform.position.y;

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.35f, 0.6f);
            fx.Motors.SetDive(1f);
            fx.Motors.Tick(dt);
            Physics.Simulate(dt);
            Assert.Less(fx.Motors.VerticalVelocity, 0f, "dive pulse should push downward");

            fx.Motors.SetDive(0f);
            for (int i = 0; i < 40; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.35f, 0.6f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            Assert.Less(fx.Fly.transform.position.y, highY - 0.02f, "K-dive should lose altitude vs hover plane");
        }

        [Test]
        public void Airborne_LowHeightWithFlap_PlaneSeeksDown()
        {
            // Mind/route descend: channels 2/3 only (h low + flap ≥ land) — no dive.
            using var fx = new LocomotionFixture();
            float dt = 0.02f;

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.9f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            for (int i = 0; i < 30; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.9f, 0.9f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            float highY = fx.Fly.transform.position.y;
            fx.Motors.SetJump(0f);
            for (int i = 0; i < 50; i++)
            {
                fx.Motors.SetHighLevelCommands(0.4f, 0f, 0.25f, 0.6f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            Assert.IsFalse(fx.Motors.IsDiveCoasting, "mind descend must not use dive");
            Assert.Less(fx.Fly.transform.position.y, highY - 0.05f, "low height plane should lose altitude");
        }

        [Test]
        public void Airborne_DiveWorksImmediatelyAfterJump()
        {
            using var fx = new LocomotionFixture();
            float dt = 0.02f;

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.85f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            // Same tick window as a climb tap: dive must not share J cooldown.
            fx.Motors.SetJump(0f);
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.4f, 0.6f);
            fx.Motors.SetDive(1f);
            fx.Motors.Tick(dt);
            Assert.Less(fx.Motors.VerticalVelocity, 0f, "K must dive even right after J");
        }

        [Test]
        public void DiveCommand_StaysLatchedUntilTickConsumes()
        {
            // Simulates SkillPromote FixedUpdate setting dive after motors already
            // ticked this frame: command must remain until the next Tick.
            using var fx = new LocomotionFixture();
            float dt = 0.02f;
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.85f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            fx.Motors.SetJump(0f);
            fx.Motors.Tick(dt);
            fx.Motors.SetDive(1f);
            Assert.GreaterOrEqual(fx.Motors.DiveCommand, 0.5f);

            // Do not SetDive(0) here — that was the recording teleop bug.
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.4f, 0.6f);
            fx.Motors.Tick(dt);
            Assert.Less(fx.Motors.VerticalVelocity, 0f);
            Assert.Less(fx.Motors.DiveCommand, 0.5f, "motor should clear dive after consume");
        }

        [Test]
        public void DiveCoast_FallsEvenWhileFullFlapCommands()
        {
            // Shift flap used to re-arm plane-seek and cancel K; coast must ignore flap.
            using var fx = new LocomotionFixture();
            float dt = 0.02f;
            fx.Motors.SetHighLevelCommands(0f, 0f, 1.2f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            fx.Motors.SetJump(0f);
            for (int i = 0; i < 50; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 1.2f, 0.9f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            float highY = fx.Fly.transform.position.y;
            fx.Motors.SetDive(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsDiveCoasting, "K should start dive coast");
            Assert.Less(fx.Motors.VerticalVelocity, -0.5f, "K should push hard down");

            for (int i = 0; i < 30; i++)
            {
                // Keep commanding full flap + high plane — coast must still fall.
                fx.Motors.SetHighLevelCommands(0f, 0f, 1.2f, 0.9f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            Assert.Less(fx.Fly.transform.position.y, highY - 0.08f, "K fall must beat Shift plane-seek");
        }

        [Test]
        public void Airborne_DescendBelowElevatedPerch_ReachesGroundFloor()
        {
            using var fx = new LocomotionFixture();
            float groundY = fx.Fly.transform.position.y;
            float dt = 0.02f;

            // Start above the floor the way an old flower perch used to trap the body.
            float perchY = groundY + 0.2f;
            Vector3 p = fx.Fly.transform.position;
            p.y = perchY;
            fx.Body.RootBody.position = p;

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.7f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            // Release flap and command descend — must not stay trapped at perch height.
            fx.Motors.SetJump(0f);
            for (int i = 0; i < 200; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.25f, 0.6f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
                if (!fx.Motors.IsAirborne)
                {
                    break;
                }
            }

            Assert.IsFalse(fx.Motors.IsAirborne, "descend should land on the ground floor");
            Assert.Less(fx.Fly.transform.position.y, perchY - 0.05f, "must leave elevated perch");
            Assert.Less(fx.Fly.transform.position.y, groundY + 0.03f, "should reach near original ground stand");
        }

        [Test]
        public void Hover_StabilizesWithoutBounce()
        {
            using var fx = new LocomotionFixture();
            float dt = 0.02f;

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.55f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);

            for (int i = 0; i < 2; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.75f, 0.9f);
                fx.Motors.SetJump(1f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            fx.Motors.SetJump(0f);
            for (int i = 0; i < 80; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.75f, 0.9f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            Assert.IsTrue(fx.Motors.IsAirborne);
            Assert.Less(Mathf.Abs(fx.Motors.VerticalVelocity), 0.05f, "should level off");

            float minY = float.MaxValue;
            float maxY = float.MinValue;
            for (int i = 0; i < 40; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.75f, 0.9f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
                float y = fx.Fly.transform.position.y;
                minY = Mathf.Min(minY, y);
                maxY = Mathf.Max(maxY, y);
            }

            Assert.Less(maxY - minY, 0.01f, "hover should stay level, not bounce");
        }

        [Test]
        public void Airborne_FlapJumpBoost_RaisesAltitudePlane()
        {
            using var fx = new LocomotionFixture();
            float standY = fx.Fly.transform.position.y;
            float dt = 0.02f;

            // Takeoff then hold flap at a mid height plane.
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.55f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            fx.Motors.SetJump(0f);
            for (int i = 0; i < 60; i++)
            {
                fx.Motors.SetHighLevelCommands(0f, 0f, 0.55f, 0.9f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            float midY = fx.Fly.transform.position.y;
            Assert.Less(midY - standY, 0.08f, "default Shift hover must settle low, not at ceiling");

            // Raise height channel (teleop Shift+J teach step) and pulse airborne J boosts.
            for (int pulse = 0; pulse < 3; pulse++)
            {
                float height = Mathf.Clamp01(0.55f + 0.2f * (pulse + 1));
                fx.Motors.SetHighLevelCommands(0f, 0f, height, 0.9f);
                fx.Motors.SetJump(1f);
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
                fx.Motors.SetJump(0f);
                for (int i = 0; i < 25; i++)
                {
                    fx.Motors.SetHighLevelCommands(0f, 0f, height, 0.9f);
                    fx.Motors.Tick(dt);
                    Physics.Simulate(dt);
                }
            }

            float highY = fx.Fly.transform.position.y;
            Assert.IsTrue(fx.Motors.IsAirborne, "should still be flying");
            Assert.Greater(highY, midY + 0.05f, "repeated flap+J should reach a higher plane");
            Assert.Greater(highY - standY, 0.08f, "should climb well above a low hover");

            // No hard ceiling: keep raising height past 1.0 and confirm further climb.
            fx.Motors.SetHighLevelCommands(0f, 0f, 2.5f, 0.9f);
            for (int i = 0; i < 40; i++)
            {
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            float uncappedY = fx.Fly.transform.position.y;
            Assert.Greater(uncappedY, highY + 0.05f, "height > 1 must climb with no altitude ceiling");
        }

        [Test]
        public void Airborne_ForwardThrust_Displaces()
        {
            using var fx = new LocomotionFixture();
            float dt = 0.02f;
            Vector3 start = fx.Fly.transform.position;

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.7f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(dt);
            Assert.IsTrue(fx.Motors.IsAirborne);

            fx.Motors.SetJump(0f);
            fx.Motors.SetHighLevelCommands(1f, 0f, 0.65f, 0.9f);
            for (int i = 0; i < 60; i++)
            {
                fx.Motors.Tick(dt);
                Physics.Simulate(dt);
            }

            float planar = Vector2.Distance(
                new Vector2(start.x, start.z),
                new Vector2(fx.Fly.transform.position.x, fx.Fly.transform.position.z));
            Assert.Greater(planar, 0.02f, "airborne forward should translate in XZ");
            Assert.IsTrue(fx.Motors.IsAirborne);
        }

        [Test]
        public void FlightHeightFlap_MarksUsingWings_BeforeTakeoff()
        {
            using var fx = new LocomotionFixture();
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.55f, 0.85f);
            fx.Motors.Tick(0.02f);
            Assert.IsFalse(fx.Motors.IsUsingWings, "walk height must not count as wing burn");

            fx.Motors.SetHighLevelCommands(0f, 0f, 0.75f, 0.9f);
            fx.Motors.Tick(0.02f);
            Assert.IsFalse(fx.Motors.IsAirborne);
            Assert.IsTrue(fx.Motors.IsUsingWings, "climb flap should burn wing energy before J");
        }
    }
}

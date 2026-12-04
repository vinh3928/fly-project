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
            float standY = fx.Body.Balance.TargetHeight;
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
        public void Jump_TakeoffThenHover_ThenLand()
        {
            using var fx = new LocomotionFixture();
            float standY = fx.Body.Balance.TargetHeight;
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
            Assert.LessOrEqual(maxY - standY, 0.065f, "must stay under altitude cap");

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
            Assert.AreEqual(standY, fx.Fly.transform.position.y, 0.005f);
            Assert.IsTrue(fx.Body.Balance.HardLockHeight);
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
    }
}

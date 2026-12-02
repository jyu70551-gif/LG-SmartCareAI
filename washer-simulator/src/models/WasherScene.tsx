import { useEffect, useRef, type ComponentRef } from 'react'
import { Canvas } from '@react-three/fiber'
import { ContactShadows, Environment, Lightformer, OrbitControls } from '@react-three/drei'
import type { Simulator } from '../state/simulator'
import { FrontLoader } from './FrontLoader'
import { TopLoader } from './TopLoader'

const cameraPositions = {
  top: [4.1, 5.4, 5.6],
  front: [3.6, 3.1, 6.3],
} satisfies Record<Simulator['washer'], [number, number, number]>

function ViewControls({ washer, view }: { washer: Simulator['washer']; view: number }) {
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null)
  useEffect(() => {
    const orbit = controls.current
    if (!orbit) return
    orbit.reset()
    orbit.object.position.set(...cameraPositions[washer])
    orbit.target.set(0, 1.35, 0)
    const damping = orbit.enableDamping
    orbit.enableDamping = false
    orbit.update()
    orbit.enableDamping = damping
    orbit.saveState()
  }, [washer, view])
  return <OrbitControls ref={controls} makeDefault enablePan={false} enableDamping
    minDistance={3.8} maxDistance={12} maxPolarAngle={Math.PI * .51} />
}

export default function WasherScene({ state, view }: { state: Simulator; view: number }) {
  return <Canvas
    fallback={<div className="canvas-note">3D 모델을 표시하려면 WebGL을 지원하는 브라우저가 필요합니다.</div>}
    camera={{ position: cameraPositions[state.washer], fov: 34 }}
    dpr={[1, 1.65]}>
    <ambientLight intensity={.75} />
    <hemisphereLight args={['#fff8f0', '#a1adbe', 1.1]} />
    <directionalLight position={[-3, 7, 5]} intensity={2.0} />
    <directionalLight position={[4, 4, -4]} intensity={1.15} color="#d8e8ff" />
    <Environment resolution={128}>
      <Lightformer form="rect" position={[-3, 4, 5]} intensity={4} scale={[4, 6, 1]} target={[0, 1, 0]} />
      <Lightformer form="rect" position={[4, 3, -2]} intensity={3} scale={[3, 5, 1]} target={[0, 1, 0]} />
      <Lightformer form="rect" position={[0, 6, 0]} intensity={3} scale={[5, 5, 1]} target={[0, 1, 0]} />
    </Environment>
    {state.washer === 'top' ? <TopLoader state={state} /> : <FrontLoader state={state} />}
    <ContactShadows position={[0, .005, 0]} opacity={.46} scale={8} blur={2.7} far={3.4} resolution={256} />
    <ViewControls washer={state.washer} view={view} />
  </Canvas>
}

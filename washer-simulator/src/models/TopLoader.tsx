import type { Simulator } from '../state/simulator'
import { Box, Cabinet, Face, Glass, Panel, Ring, Tub } from './parts'

export function TopLoader({ state }: { state: Simulator }) {
  return <Cabinet state={state}>
    <Box size={[2.04, 2.4, .24]} at={[0, 1.32, .884]} color="#abb3bf" />
    <Box size={[2.04, 2.4, .24]} at={[0, 1.32, -.884]} color="#a2aab6" />
    {[-1, 1].map(side =>
      <Box key={side} size={[.23, 2.4, 1.91]} at={[side * .912, 1.32, 0]} color="#acb5c0" />)}
    <Box size={[2.02, .17, 1.98]} at={[0, .18, 0]} color="#848e9b" />
    <Box size={[.35, .036, .017]} at={[0, 2.25, 1.006]} color="#d6dce3" radius={.008} />
    <Face width={2.02} height={1.98} hole={.762} cutout={.075} position={[0, 2.53, 0]}
      rotation={[-Math.PI / 2, 0, 0]} color="#2f3540" />
    <group position={[0, 2.58, -.075]}>
      <Tub key={state.course} radius={.758} depth={1.18} state={state} />
      <Ring radius={.756} thickness={.056} at={[0, .002, 0]} color="#929fae" />
      <Glass radius={.748} at={[0, .025, 0]} />
      <Box size={[.42, .078, .13]} at={[0, .056, .73]} color="#535d6a" radius={.033} />
    </group>
    <Box size={[2.02, .23, .3]} at={[0, 2.61, -.841]} color="#353b45" />
    <group position={[0, 2.695, -.853]} rotation={[-.53, 0, 0]}>
      <Panel at={[0, 0, 0]} state={state} top />
    </group>
  </Cabinet>
}

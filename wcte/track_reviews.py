"""Late physical and detector-evidence comparisons for the analytic fitter."""

from dataclasses import dataclass, field


@dataclass
class ReviewContext:
    """Hold the event-local detector hypotheses and the shared review state."""

    choice: object
    particle: str
    optics: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    optical_origins: dict = field(default_factory=dict)
    soft_by_shape: dict = field(default_factory=dict)
    beam_anchor: tuple | None = None
    early_mechanical: list = field(default_factory=list)
    classified: dict = field(default_factory=dict)

    def qualify(self, records):
        """Evaluate each candidate's calorimetric assignment once per event."""
        from optical_calorimeter import assign

        classified = self.classified
        for trial in records:
            key = id(trial)
            if key not in classified:
                # Keep the original alive because the assignment can return a copy.
                classified[key] = (trial, assign(self.choice, trial, self.calibration))
        return [classified[id(trial)][1] for trial in records]

    def finish(self, records, choose):
        """Evaluate late light, topology and count competitors in the established order."""
        choice, particle = self.choice, self.particle
        event = choice.event
        optics, calibration = self.optics, self.calibration
        optical_origins, soft_by_shape = self.optical_origins, self.soft_by_shape
        beam_anchor, early_mechanical = self.beam_anchor, self.early_mechanical
        qualify = self.qualify

        from realized_electron import compare as conditional_conversions
        from indirect_light import compare as reflected
        from conversion_cascade_fit import compare as finite_showers
        from ridge_cascade import compare as shower_ridges

        records = (
            records
            + finite_showers(choice, records)
            + shower_ridges(choice, records, optical_origins, calibration)
        )
        from pair_conversion_evidence import compare as photon_pairs

        records = records + photon_pairs(choice, records)
        from joint_shower_sources import compare as joint_showers

        records = records + joint_showers(
            choice, records, soft_by_shape, optical_origins, calibration
        )
        from multiple_cascades import compare as more_cascades

        records = records + more_cascades(choice, records, optics)
        from background_shower_clusters import compare as cluster_showers

        records = records + cluster_showers(choice, records, optics)
        from shower_recoil import compare as recoil_sites

        records = records + recoil_sites(choice, records)
        from separated_pair import compare as pair_angles

        records = records + pair_angles(choice, records)
        records = records + conditional_conversions(choice, records)
        records = records + reflected(choice, records)
        records = qualify(records)
        common = tuple(records)
        from terminal_residual import compare as terminal_tracks
        from matched_light_fields import compare as matched_fields

        records = records + terminal_tracks(choice, common, optics)
        records = records + qualify(matched_fields(choice, common))
        if beam_anchor is not None:
            from late_beam_prefix import compare as late_prefixes
            from matched_elastic_light import compare as matched_elastic
            from rounded_elastic_turns import compare as rounded_elastic
            from backward_recoil import compare as backward_recoil
            from continuous_recoil import compare as continuous_recoil
            from overlapping_beam_light import compare as independent_beam
            from unresolved_beam import compare as unresolved_beam
            from wide_residual_search import compare as wider_search
            from joint_reaction import compare as shadow_reactions
            from short_intermediate_arc import compare as intermediate_arcs
            from shared_central_ring import compare as merge_while_preserving_companion
            from mixed_material_recoil import compare as mixed_recoil

            records = records + qualify(late_prefixes(choice, common, particle))
            records = records + matched_elastic(choice, common, beam_anchor, particle)
            records = records + qualify(
                wider_search(choice, records, optics, beam_anchor)
            )
            records = records + shadow_reactions(
                choice, records, beam_anchor, particle, optics
            )
            records = rounded_elastic(choice, records)
            records = records + qualify(
                independent_beam(choice, records, early_mechanical, optics, particle)
            )
            records = records + unresolved_beam(choice, records, beam_anchor, particle)
            if any("continuous_paths" in row for row in records):
                recoils = backward_recoil(choice, records, optics, particle)
                records = (
                    records + recoils + continuous_recoil(choice, records, recoils)
                )
            else:
                records = records + intermediate_arcs(choice, records, optics)
                records = records + merge_while_preserving_companion(
                    choice, records, beam_anchor, particle
                )
                records = records + mixed_recoil(choice, records)
        from observable_electron_turns import partition as resolve_electron
        from receiver_dispersion import rescore
        from simultaneous_turns import point
        from visible_ring_recovery import compare as recover_visible_ring
        from buried_optical_ridge import compare_nearby as recover_buried_ridge
        from late_residual_charge import compare as reconsider_residual
        from residual_shower_competitor import compare as shower_alternative
        from shared_residual_ring import (
            merge as merge_shared_residual,
            reconcile as reconcile_common_cone,
        )
        from distinct_ring_evidence import compare as resolve_distinct_rings
        from retained_daughter_light import compare as matched_daughter
        from matched_beam_continuation import compare as matched_beam_turn
        from matched_track_section import compare as matched_track_section
        from retained_photon_pair import compare as matched_photon_pair
        from charged_daughter_grid import compare as resolve_hadronic_daughter

        records = rescore(choice, records)
        leader = max(records, key=lambda row: point(row, event))
        recovered = recover_buried_ridge(choice, leader, optical_origins, records)
        residual, bounded = reconsider_residual(choice, leader, optics)
        recovered = [
            merge_shared_residual(choice, leader, row) for row in recovered + residual
        ]
        recovered += shower_alternative(choice, leader, residual)
        recovered += bounded
        recovered += matched_daughter(choice, leader, records)
        recovered += matched_beam_turn(choice, leader, records, beam_anchor, particle)
        additional = matched_track_section(choice, leader, records)
        additional += matched_photon_pair(
            choice, leader, records, beam_anchor, particle
        )
        additional += resolve_hadronic_daughter(choice, leader, particle)
        common = records + rescore(choice, recovered)

        def finalize(rows):
            ranked = list(resolve_distinct_rings(choice, rows))
            selected = max(range(len(ranked)), key=lambda i: point(ranked[i], event))
            ranked[selected] = resolve_electron(
                choice, reconcile_common_cone(choice, ranked[selected])
            )
            return recover_visible_ring(choice, ranked, selected, resolve_electron)

        before = finalize(common)
        selected = before
        incumbent = max(before, key=lambda row: point(row, event))
        if additional:
            # Retain the established partition if the extra comparison
            # supplies less detector evidence.
            revised = finalize(common + rescore(choice, additional))
            challenger = max(revised, key=lambda row: point(row, event))
            if point(challenger, event) > point(incumbent, event) + 1.0e-9:
                selected, incumbent = revised, challenger

        from short_entrance_recoil import compare as entrance_recoil

        recoils = rescore(choice, entrance_recoil(choice, incumbent, particle))
        best_recoil = max(recoils, key=lambda row: point(row, event), default=None)
        if (
            best_recoil is not None
            and point(best_recoil, event) > point(incumbent, event) + 1.0e-9
        ):
            return selected + [best_recoil]

        from replace_prompt_pulse import compare as replace_background_pulse

        alternatives = replace_background_pulse(choice, incumbent, selected)
        pulse = max(alternatives, key=lambda row: point(row, event), default=None)
        if pulse is not None and point(pulse, event) > point(incumbent, event) + 1.0e-9:
            return selected + [pulse]

        # Resolve the two-ring beam and shower only if the leading comparison
        # still supports two rings. The compound fit must itself win.
        if incumbent["count"] == leader["count"] == 2:
            from resolved_beam_companion import compare as resolve_beam_under_shower

            for candidate in rescore(
                choice, resolve_beam_under_shower(choice, leader, records, particle)
            ):
                resolved = resolve_electron(
                    choice, reconcile_common_cone(choice, candidate)
                )
                if (
                    resolved["count"] == 2
                    and point(resolved, event) > point(incumbent, event) + 1.0e-9
                ):
                    selected = selected + [resolved]
                    incumbent = resolved
                    break
        from near_wall_electron import compare as recover_near_wall_electron
        from retained_wall_tracks import compare as recover_connected_wall_tracks
        from connected_residual_pair import compare as recover_detached_pair
        from linked_pion_tracks import compare as recover_linked_pion
        from bridged_pion_tracks import compare as bridge_split_tracks
        from continuous_aperture_path import compare as fit_continuous_path
        from short_pion_bridge import compare as recover_short_middle_track
        from short_proton_bridge import compare as recover_short_proton_track
        from beam_footprint_split import compare as resolve_shared_beam_footprint
        from surveyed_breakpoints import compare as move_beam_breakpoints
        from timed_beam_delta import compare as compare_secondary_clock

        revised = selected + recover_near_wall_electron(choice, incumbent, selected)
        incumbent = max(revised, key=lambda row: point(row, event))
        revised = (
            revised
            + recover_connected_wall_tracks(choice, incumbent, revised)
            + recover_detached_pair(choice, incumbent, revised, particle)
        )
        incumbent = max(revised, key=lambda row: point(row, event))
        revised += (
            recover_linked_pion(choice, incumbent, revised, particle)
            + bridge_split_tracks(choice, incumbent, revised, particle)
            + fit_continuous_path(choice, incumbent, revised, particle)
            + recover_short_middle_track(choice, incumbent, revised, particle)
        )
        incumbent = max(revised, key=lambda row: point(row, event))
        revised += move_beam_breakpoints(choice, incumbent, revised, particle)
        shared = resolve_shared_beam_footprint(choice, revised, particle)
        secondary = compare_secondary_clock(choice, shared, particle)
        if secondary is not shared:
            return secondary if choose(list(shared), event)[1]["count"] == 2 else shared
        from aperture_guided_recoil import compare as recover_guided_recoil
        from annular_residual_search import compare as recover_residual_annulus
        from bounded_contour_review import compare as compare_bounded_contour
        from continuous_cone_review import compare as compare_continuous_cone
        from elastic_terminal_pion import compare as recover_elastic_terminal_pion
        from matched_photon_branch import compare as compare_photon_branch
        from mixed_hadron_history import compare as compare_hadron_masses
        from receiver_geometry_holdout import compare as compare_receiver_geometry
        from resolved_electron_residual import compare as recover_electron_residual
        from returned_beam_bend import compare as resolve_returned_bend
        from shower_or_charged_chain import compare as compare_charged_shower
        from terminal_after_grouped_track import compare as recover_grouped_terminal

        selected = shared + (
            recover_guided_recoil(choice, shared, particle)
            or recover_residual_annulus(choice, shared, particle)
            or recover_electron_residual(choice, shared, particle)
            or compare_bounded_contour(choice, shared)
        )
        selected += resolve_returned_bend(choice, selected, particle)
        selected += compare_continuous_cone(choice, selected, particle)
        selected += recover_elastic_terminal_pion(choice, selected, particle)
        selected += recover_grouped_terminal(choice, selected, particle)
        selected = compare_photon_branch(choice, selected)
        selected += compare_charged_shower(choice, selected, particle)
        selected += compare_hadron_masses(choice, selected, particle)
        from specular_beam_window import compare as recover_window_track
        from rounded_elastic_turns import confirm_short_return
        from repeatable_turns import compare as confirm_independent_turns
        from repeatable_turns import confirm_missing_middle
        from unresolved_excursion import compare as confirm_connected_turns
        from connected_excursion_fit import compare as refit_connected_excursion
        from early_aperture_daughter import compare as recover_early_aperture_daughter
        from linked_mass_transition import compare as recover_linked_mass_transition
        from intervening_hadron_tracks import compare as recover_intervening_track
        from local_recoil_evidence import compare as resolved_recoils
        from aperture_residual_contour import compare as recover_aperture_contour
        from downstream_bend_review import compare as resolve_downstream_bend
        from detached_pion_replacement import compare as replace_detached_pion
        from mixed_mass_contours import compare as recover_mixed_contours
        from detached_charged_pair import compare as resolve_detached_path
        from same_mass_recoil import compare as recover_same_mass_recoil

        selected += compare_receiver_geometry(choice, selected)
        selected += recover_window_track(choice, selected, particle)
        selected += recover_short_proton_track(choice, selected, particle)
        selected += recover_intervening_track(choice, selected, particle)
        selected += resolved_recoils(choice, selected)
        selected += recover_aperture_contour(choice, selected, particle)
        selected += resolve_downstream_bend(choice, selected, particle)
        selected += recover_mixed_contours(choice, selected, particle)
        selected += resolve_detached_path(choice, selected, particle)
        selected = confirm_independent_turns(
            choice, confirm_short_return(choice, selected), particle
        )
        selected = confirm_missing_middle(choice, selected, particle)
        selected = confirm_connected_turns(choice, selected, particle)
        selected += refit_connected_excursion(choice, selected, particle)
        selected += recover_linked_mass_transition(choice, selected, particle)
        selected += recover_early_aperture_daughter(choice, selected, particle)
        reference = max(selected, key=lambda row: point(row, event))
        if reference["count"] == 1:
            return selected + recover_same_mass_recoil(choice, selected, particle)
        if reference["count"] == 2:
            return selected + replace_detached_pion(choice, selected, particle)
        return selected
